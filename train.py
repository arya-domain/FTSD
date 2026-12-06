"""Single-resident-policy on-policy self-distillation.

    L = (1 - rho) * (L_cur + lambda_neg * L_neg)  +  rho * L_temp  +  lambda_ce * L_ce

No second parameter set is ever resident: the privileged self-teacher is the same
weights, evaluated under torch.no_grad() on a demonstration-conditioned prompt. The
demonstration for a rollout is chosen hierarchically -- a verified sibling from the
same rollout group, else the cached best-verified trajectory for that problem, else
the reference solution -- so every rollout has a target, on-policy or not.

  L_cur   fresh on-policy signal. Student vs. privileged-teacher generalized JSD
          (top-100 + tail, alpha=0.5) over the student's own sampled tokens.

  L_neg   privileged hard-negative suppression. An unlikelihood hinge over the
          student's own top-K candidates that the privileged teacher rejects by a
          margin -- reuses L_cur's logits, no extra forward pass.

  L_temp  stability signal. Per problem, a CPU-resident cache holds a sparse top-K
          teacher distribution computed at an earlier step; replayed each step
          against the current policy on a batch drawn independently of the fresh
          rollout batch, refreshed only every H steps (piecewise-constant target).
          Maintained and sampled under a quality-and-coverage rule so the cache does
          not collapse onto one behavioral shape (CACHE_BETA; 0 = reward-only).

  L_ce    reward-adaptive answer anchor. Cross-entropy on the full golden solution,
          weighted per problem by how far its smoothed recent reward sits below a
          target -- fades to zero once a problem is reliably solved on-policy.

Every demonstration (sibling, cached, or golden) is trimmed to its verifiable answer
content before being shown to the privileged teacher, so the teacher's context is not
shaped by reasoning text that varies with the demonstration's origin.

The cache is per-problem, per-rank, CPU-resident (~100 KB/trajectory).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import deepspeed
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    clean_thinking_trace,
    compute_generalized_jsd,
    format_golden_solution,
    format_teacher_prompt,
    generalized_jsd_logp,
    load_jsonl,
    render_student_prompt,
    round4,
    score_response,
    tail_logp_from_topk,
)


# ---------------------------------------------------------------------------
# Eval subprocess. Generation caps are tool-use-sized (a correct answer is <200 tok);
# a larger cap only inflates the ~1% degenerate looping generations into multi-minute
# stalls in this co-resident vLLM subprocess (see run_repro_30 post-mortem).
# ---------------------------------------------------------------------------

def run_eval_subprocess(
    ckpt_dir: Path | str,
    task_data: Path | str,
    out_json: Path | str,
    n: int = 16,
    eval_gpu: str | int = "0,1,2,3,4,5,6,7",
    gpu_memory_utilization: float = 0.28,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tokens: int | None = 512,
    seed: int = 42,
    eval_max_model_len: int = 4096,
) -> dict[str, Any]:
    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "val.py"),
        "--model", str(ckpt_dir),
        "--task", str(task_data),
        "--out", str(out_json),
        "--n", str(n),
        "--temperature", str(temperature),
        "--top-p", str(top_p),
        "--seed", str(seed),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--max-model-len", str(eval_max_model_len),
        "--batch-size", "4",
    ]
    if max_tokens is not None:
        base_cmd += ["--max-tokens", str(max_tokens)]

    clean_env = {
        k: v for k, v in os.environ.items()
        if not any(x in k for x in ["TORCH", "RANK", "WORLD", "LOCAL_RANK", "LOCAL_WORLD", "GROUP", "ROLE", "MASTER"])
    }
    clean_env["PYTHONPATH"] = str(Path(__file__).resolve().parent) + (f":{os.environ['PYTHONPATH']}" if "PYTHONPATH" in os.environ else "")

    gc.collect()
    torch.cuda.empty_cache()

    gpu_list = [g.strip() for g in str(eval_gpu).strip().split(",") if g.strip()]
    num_shards = len(gpu_list)
    try:
        if num_shards <= 1:
            env = clean_env.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_list[0] if gpu_list else "0"
            subprocess.run(base_cmd, env=env, check=True)
            if Path(out_json).exists():
                return json.loads(Path(out_json).read_text())
        else:
            procs = []
            for shard_id, g in enumerate(gpu_list):
                env = clean_env.copy()
                env["CUDA_VISIBLE_DEVICES"] = g
                shard_cmd = base_cmd + ["--num-shards", str(num_shards), "--shard-id", str(shard_id)]
                procs.append(subprocess.Popen(shard_cmd, env=env))
            failed = [(i, p.wait()) for i, p in enumerate(procs) if p.wait() != 0]
            if failed:
                print(f"[method] Warning: eval shards failed: {failed}. Merging available...", flush=True)
            from val import merge_shards
            res = merge_shards(out_json, num_shards)
            gc.collect()
            torch.cuda.empty_cache()
            return res
    except Exception as e:
        print(f"[method] Subprocess evaluation failed: {e}", flush=True)
    return {"avg_at_n": 0.0, "num_questions": 0, "num_correct": 0}


# ---------------------------------------------------------------------------

def get_global_token_sum(local_count: int, device: torch.device) -> float:
    val = torch.tensor(float(local_count), device=device)
    if dist.is_initialized():
        dist.all_reduce(val, op=dist.ReduceOp.SUM)
    return max(1.0, val.item())


def save_checkpoint(engine, tokenizer, output_dir: Path, step: int, elapsed_time: float,
                    wall_clock: float, cache_state: Any = None):
    output_dir.mkdir(parents=True, exist_ok=True)
    engine.module.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "resume_state.json").write_text(json.dumps(round4({
        "global_step": step,
        "training_time_s": elapsed_time,
        "wall_clock_time_s": wall_clock,
    }), indent=2) + "\n")
    if cache_state is not None:
        with (output_dir / "temporal_cache_rank0.pkl").open("wb") as h:
            pickle.dump(cache_state, h)
    if hasattr(os, "posix_fadvise"):
        for p in output_dir.rglob("*"):
            if p.is_file():
                try:
                    with p.open("rb") as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TaskDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer, max_prompt_tokens: int = 2048):
        self.items = []
        self.n_filtered = 0
        for raw in load_jsonl(path):
            student_ids = tokenizer.encode(render_student_prompt(tokenizer, raw), add_special_tokens=False)
            if len(student_ids) > max_prompt_tokens:
                # Follow the SDPO reference: drop overlong prompts, do not truncate them.
                self.n_filtered += 1
                continue
            golden_text = format_golden_solution(raw)
            golden_ids = tokenizer.encode(golden_text, add_special_tokens=False)
            if not golden_ids or golden_ids[-1] != tokenizer.eos_token_id:
                golden_ids = golden_ids + [tokenizer.eos_token_id]
            # The CE anchor supervises the full golden sequence, reasoning span included.
            # L_cur also carries a reasoning-shaping signal, but only while the fresh
            # privileged branch stays informative; CE is the one term whose target does
            # not depend on the current rollout, so it is the only signal guaranteed to
            # still cover the reasoning span once L_cur's disagreement collapses to zero.
            ce_mask_start = 0
            # action count for the balanced (single/multi tool) sampler
            num_actions = 1
            if raw.get("kind") == "tooluse":
                try:
                    _al = json.loads(raw["answer"]) if isinstance(raw["answer"], str) else raw["answer"]
                    if isinstance(_al, list):
                        num_actions = max(1, len(_al))
                except Exception:
                    num_actions = 1
            self.items.append({
                "example": raw,
                "student_prompt_ids": student_ids,
                "golden_text": golden_text,
                "golden_ids": golden_ids,
                "ce_mask_start": ce_mask_start,
                "answer": raw["answer"],
                "kind": raw["kind"],
                "idx": int(raw.get("idx", len(self.items))),
                "num_actions": num_actions,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ---------------------------------------------------------------------------
# Balanced single/multi-tool stratified sampler
# ---------------------------------------------------------------------------

class BalancedStratifiedDistributedSampler(torch.utils.data.Sampler):
    """Every global batch of `global_batch_size` gets a fixed single-/multi-action
    mix (`single_per_batch` single-tool problems, the rest multi-tool). Single
    problems are walked sequentially; multi problems cycle. Non-tooluse -> plain
    shuffled distributed sampling.
    """

    def __init__(self, dataset, num_replicas, rank, local_batch_size,
                 single_per_batch=25, shuffle=True, seed=42):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.seed = seed
        self.local_batch_size = local_batch_size
        self.global_batch_size = num_replicas * local_batch_size
        self.is_tooluse = len(dataset) > 0 and dataset.items[0].get("kind") == "tooluse"
        if self.is_tooluse:
            self.single_idx = [i for i, x in enumerate(dataset.items) if x.get("num_actions", 1) <= 1]
            self.multi_idx = [i for i, x in enumerate(dataset.items) if x.get("num_actions", 1) > 1]
            self.s_per_batch = min(single_per_batch, self.global_batch_size)
            self.m_per_batch = self.global_batch_size - self.s_per_batch
            self.batches_per_epoch = max(1, len(self.single_idx) // max(1, self.s_per_batch))
            self.num_samples = self.batches_per_epoch * self.local_batch_size
        else:
            self.num_samples = len(dataset) // num_replicas

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        if not self.is_tooluse:
            order = (torch.randperm(len(self.dataset), generator=g).tolist()
                     if self.shuffle else list(range(len(self.dataset))))
            order = order[: self.num_samples * self.num_replicas]
            out = []
            n_b = len(order) // self.global_batch_size
            for b in range(n_b):
                s = b * self.global_batch_size + self.rank * self.local_batch_size
                out.extend(order[s: s + self.local_batch_size])
            return iter(out)
        if self.shuffle:
            perm_s = [self.single_idx[i] for i in torch.randperm(len(self.single_idx), generator=g).tolist()]
            perm_m = [self.multi_idx[i] for i in torch.randperm(len(self.multi_idx), generator=g).tolist()]
        else:
            perm_s, perm_m = list(self.single_idx), list(self.multi_idx)
        out = []
        for b in range(self.batches_per_epoch):
            s_chunk = perm_s[b * self.s_per_batch:(b + 1) * self.s_per_batch]
            m_chunk = ([perm_m[(b * self.m_per_batch + i) % len(perm_m)] for i in range(self.m_per_batch)]
                       if perm_m and self.m_per_batch > 0 else [])
            batch = s_chunk + m_chunk
            out.extend(batch[self.rank * self.local_batch_size:(self.rank + 1) * self.local_batch_size])
        return iter(out)


# ---------------------------------------------------------------------------
# Temporal prediction cache
# ---------------------------------------------------------------------------

class TemporalCache:
    """Per-problem store of a best-verified trajectory + its stale top-K teacher
    distribution. All tensors CPU-resident. Keyed by problem idx (this rank's shard).

    Replacement trades quality against coverage. A purely reward-optimal rule is not
    information-optimal: it can overwrite a stored trajectory with a near-duplicate (same
    action-sequence "shape") whenever reward ticks up, regardless of whether the cache,
    as a population of per-problem entries, still covers a diverse set of behaviours.
    This is a greedy approximation to quality-weighted diverse subset selection:
        gain(candidate) = quality_gain + beta * [complementarity(candidate) - complementarity(incumbent)]
        complementarity(e) = 1 - max_j sim(sig(e), sig(e_j))   over the REST of the cache
    accept iff gain > delta. `beta = 0` recovers the original reward-only rule exactly
    (the complementarity terms cancel out of the comparison), so this is a strict
    generalization, not a behavior change, when beta is left at its default.
    `sig` is a cheap structural signature (e.g. the tool-call action sequence) supplied
    by the caller -- no extra forward pass. Entries with an empty/absent signature
    (e.g. MCQ, which has no action structure) get complementarity 0 for both candidate
    and incumbent, so the beta term cancels and the rule is exactly reward-only there.
    """

    def __init__(self, topk: int, refresh_interval: int, replace_delta: float, beta: float = 0.0):
        self.K = topk
        self.H = refresh_interval
        self.delta = replace_delta
        self.beta = beta
        self.store: dict[int, dict[str, Any]] = {}

    def ready(self, idx: int) -> bool:
        e = self.store.get(idx)
        return e is not None and e.get("q_topk_logp") is not None

    def get(self, idx: int):
        return self.store.get(idx)

    @staticmethod
    def _edit_distance(a: tuple, b: tuple) -> int:
        """Levenshtein distance over the signature sequence (order- and multiplicity-
        sensitive, unlike set Jaccard: (search,buy) vs (buy,search) and (search,) vs
        (search,search,search) are NOT treated as identical)."""
        la, lb = len(a), len(b)
        if la == 0:
            return lb
        if lb == 0:
            return la
        prev = list(range(lb + 1))
        for i in range(1, la + 1):
            cur = [i] + [0] * lb
            ai = a[i - 1]
            for j in range(1, lb + 1):
                cost = 0 if ai == b[j - 1] else 1
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            prev = cur
        return prev[lb]

    @staticmethod
    def _similarity(a: tuple, b: tuple) -> float:
        """1 - normalized edit distance in [0, 1]; 1.0 for two empty signatures."""
        if not a and not b:
            return 1.0
        d = TemporalCache._edit_distance(a, b)
        return 1.0 - d / max(len(a), len(b))

    def _complementarity(self, sig: tuple, exclude_idx: int) -> float:
        """1 - similarity to the nearest neighbor already in the cache (excluding `exclude_idx`)."""
        if not sig:
            return 0.0
        sims = [self._similarity(sig, e["sig"]) for j, e in self.store.items()
                if j != exclude_idx and e.get("sig")]
        return (1.0 - max(sims)) if sims else 1.0

    def maybe_replace(self, idx: int, traj_ids: list[int], reward: float, sig: tuple = ()) -> bool:
        """Install/replace the stored trajectory iff its quality+coverage gain beats the
        incumbent's (or there is no entry yet). Marks the entry for prediction refresh."""
        e = self.store.get(idx)
        if e is None:
            accept = True
        else:
            gain = reward - e["r_tilde"]
            if self.beta > 0.0:
                gain += self.beta * (self._complementarity(sig, idx) - self._complementarity(e.get("sig", sig), idx))
            accept = gain > self.delta
        if accept:
            self.store[idx] = {
                "yt_ids": list(traj_ids),
                "r_tilde": float(reward),
                "q_topk_ids": None,
                "q_topk_logp": None,
                "q_tail_logp": None,
                "s_p": -1,
                "dirty": True,
                "sig": sig,
            }
            return True
        return False

    def due(self, idx: int, cur_step: int) -> bool:
        e = self.store.get(idx)
        if e is None:
            return False
        return e["dirty"] or (cur_step - e["s_p"] >= self.H)

    def set_predictions(self, idx: int, topk_ids: torch.Tensor, topk_logp: torch.Tensor,
                        tail_logp: torch.Tensor, cur_step: int):
        e = self.store[idx]
        e["q_topk_ids"] = topk_ids.detach().to(torch.int32).cpu().contiguous()
        e["q_topk_logp"] = topk_logp.detach().to(torch.float16).cpu().contiguous()
        e["q_tail_logp"] = tail_logp.detach().to(torch.float16).cpu().contiguous()
        e["s_p"] = int(cur_step)
        e["dirty"] = False

    def stats(self) -> dict[str, float]:
        ready = [e for e in self.store.values() if e.get("q_topk_logp") is not None]
        sigs = [e["sig"] for e in self.store.values() if e.get("sig")]
        counts: dict[tuple, int] = {}
        for s in sigs:
            counts[s] = counts.get(s, 0) + 1
        n = len(sigs)
        sig_entropy = -sum((c / n) * math.log(c / n) for c in counts.values()) if n else 0.0
        return {
            "size": float(len(self.store)),
            "ready": float(len(ready)),
            "mean_r_tilde": (sum(e["r_tilde"] for e in ready) / len(ready)) if ready else 0.0,
            "sig_entropy": sig_entropy,
            "n_unique_sigs": float(len(counts)),
        }


def diverse_sample(cache: "TemporalCache", ready: list[int], n: int, rng: random.Random) -> list[int]:
    """Stratified-by-signature replay sample.

    With a single-slot, binary-reward cache the redundancy that costs L_temp is in the
    READ path: uniform sampling reproduces whatever shape is over-represented in the
    cache on every step (e.g. 30 sendHttpRequest-shaped entries against 5 getWeather-
    shaped ones), over-teaching common shapes and starving rare ones. Grouping ready
    entries by their stored structural signature and round-robining across groups
    (shuffled within and across) makes the replay batch closer to uniform over
    BEHAVIOURS rather than uniform over STORED COPIES. beta=0 falls back to the plain
    uniform `rng.sample`, so this is opt-in."""
    groups: dict[tuple, list[int]] = {}
    for pidx in ready:
        groups.setdefault(cache.store[pidx].get("sig", ()), []).append(pidx)
    for g in groups.values():
        rng.shuffle(g)
    order = list(groups.values())
    rng.shuffle(order)
    out, gi = [], 0
    while len(out) < n and any(order):
        g = order[gi % len(order)]
        if g:
            out.append(g.pop())
        gi += 1
    return out


# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Temporal-Cache Self-Distillation")
    p.add_argument("--model", default="models/Qwen3-8B")
    p.add_argument("--data", default=str(Path(__file__).resolve().parent / "data" / "tooluse_train.json"))
    p.add_argument("--val-data", default=str(Path(__file__).resolve().parent / "data" / "tooluse_test.json"))
    p.add_argument("--output", default=str(Path(__file__).resolve().parent / "results" / "tooluse" / "run_1"))
    p.add_argument("--deepspeed", default=str(Path(__file__).resolve().parent / "ds_zero1.json"))
    p.add_argument("--global-batch-size", type=int, default=32)
    p.add_argument("--rollouts", type=int, default=8)
    # Prompt/reprompt ceilings follow the SDPO reference (prompts are short, so this is
    # harmless). Generation caps are kept task-sized: a correct answer is <200 tok, and an 8192 response cap
    # turns the ~1% of degenerate looping generations into multi-minute stalls (training
    # .generate() and, worse, the co-resident vLLM eval -- see run_repro_30 post-mortem).
    p.add_argument("--max-rollout-tokens", type=int, default=1024)   # training rollout cap
    p.add_argument("--max-prompt-tokens", type=int, default=2048)    # SDPO reference: data.max_prompt_length
    p.add_argument("--max-reprompt-tokens", type=int, default=10240) # SDPO reference: max_reprompt_len
    p.add_argument("--val-max-tokens", type=int, default=512)        # eval generation cap (decoupled from rollout cap)
    p.add_argument("--eval-max-model-len", type=int, default=4096)   # eval vLLM context (2048 prompt + 512 gen + margin)
    p.add_argument("--rollout-chunk", type=int, default=2,
                   help="generate rollouts for this many problems per .generate() call (0 = whole local batch); "
                        "bounds HF-generate KV memory / caps the cost of a single runaway rollout")
    p.add_argument("--loss-micro-batch", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--topk", type=int, default=100, help="top-K for L_cur JSD")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--dont-reprompt-on-self-success", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--lr-decay-steps", type=int, default=200)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--max-training-seconds", type=float, default=18000.0,
                   help="budget on accumulated optimization time (metrics `training_time_s`): "
                        "the sum of per-step times, excluding init, validation, checkpointing "
                        "and cache bulk refresh. Wall-clock is logged but does not stop the run.")
    p.add_argument("--val-every-steps", type=int, default=1)
    p.add_argument("--val-n", type=int, default=16)
    p.add_argument("--val-temperature", type=float, default=0.6)
    p.add_argument("--val-top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-gpu", default="0,1,2,3,4,5,6,7")
    p.add_argument("--eval-gpu-memory-utilization", type=float, default=0.28)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--attn-implementation", default="flash_attention_2")
    # --- temporal cache ---
    p.add_argument("--temporal", action=argparse.BooleanOptionalAction, default=True,
                   help="on = L_cur + L_temp; off = L_cur only, no cache (ablation control)")
    p.add_argument("--temp-replay-mult", type=int, default=1,
                   help="replay this many x local_batch_size cached trajectories per step (coverage of the L_temp anchor)")
    p.add_argument("--cache-topk", type=int, default=32, help="top-K stored per cached token position")
    p.add_argument("--refresh-interval", type=int, default=4, help="H: recompute q~ every H steps")
    p.add_argument("--tau-succ", type=float, default=0.5, help="verifier threshold for a 'verified' trajectory")
    p.add_argument("--replace-delta", type=float, default=0.0, help="reward margin to replace the stored trajectory")
    p.add_argument("--cache-beta", type=float, default=0.0,
                   help="diversity weight in cache maintenance (0 = reward-only rule); "
                        "gain = quality_gain + beta*(complementarity(candidate) - complementarity(incumbent))")
    # --- privileged hard-negative suppression (L_neg): an additive, targeted unlikelihood
    #   term over the student's OWN top-K candidates. It leaves L_cur's JSD at its original
    #   magnitude and instead penalizes only the specific candidates the privileged teacher
    #   rejects by a margin:
    #     N_t     = { v in TopK(p_t) : log p_t(v) - log q_t(v) > gamma }
    #     L_neg_t = mean_{v in N_t} ( log p_t(v) - sg[log q_t(v)] - gamma )
    #   Applied to L_cur only: the term needs the teacher's log-prob AT THE STUDENT'S current
    #   top-K, which is available exactly when both forward passes run together. The L_temp
    #   cached teacher stores only its own top-K, so log q~(v) at an arbitrary v is not
    #   available at replay time. lambda-neg-hinge=0 disables the term entirely.
    p.add_argument("--lambda-neg-hinge", type=float, default=0.0,
                   help="hard-negative suppression coefficient (0 = off, plain L_cur)")
    p.add_argument("--neg-hinge-gamma", type=float, default=0.5,
                   help="margin: only student-top-K tokens v with log p(v)-log q(v) > gamma are suppressed")
    p.add_argument("--neg-hinge-tau-p", type=float, default=0.0,
                   help="optional plausibility floor on p(v) (raw prob, 0 = no filtering beyond the margin)")
    p.add_argument("--cache-seed", action=argparse.BooleanOptionalAction, default=True,
                   help="seed a problem's cache with the golden trajectory on first sight")
    p.add_argument("--cache-seed-n", type=int, default=128,
                   help="pre-seed this many problems' caches (golden trajectory, base model) before training, "
                        "so L_temp is a live stabilizer from step 1")
    p.add_argument("--loop-truncate", action=argparse.BooleanOptionalAction, default=True,
                   help="truncate a rollout at the first exact repeat of an Action/Action-Input block")
    # --- reward-adaptive golden CE anchor ---
    #   L += lambda_ce * sum_p w_p * CE(golden_p | x_p) / (active golden tokens)
    #   w_p = clip((ce_tau_target - s_hat_p) / ce_tau_target, 0, 1)
    #   s_hat_p = EMA (rate ce_reward_ema) over recurrences of the problem's MEAN group reward.
    #   Self-gates: on a task the policy solves, w_p -> 0 (CE fades); on a near-chance task
    #   (MCQ) w_p stays ~1 (CE is the load-bearing teaching signal). See docs.
    p.add_argument("--lambda-ce", type=float, default=0.0,
                   help="golden CE coefficient (0 = off; 0.1 recommended for MCQ tasks)")
    p.add_argument("--adaptive-ce", action=argparse.BooleanOptionalAction, default=True,
                   help="weight CE per problem by difficulty w_p; --no-adaptive-ce = flat CE on every problem")
    p.add_argument("--ce-tau-target", type=float, default=0.6, help="target mean reward above which w_p -> 0")
    p.add_argument("--ce-reward-ema", type=float, default=0.3, help="EMA rate for the per-problem mean-reward estimate")
    # --- schedules, sampler, checkpointing ---
    p.add_argument("--rho-cyc-min", type=float, default=0.3,
                   help="temporal mixing coefficient at the start of each cycle "
                        "(set equal to --rho-cyc-max for a constant rho)")
    p.add_argument("--rho-cyc-max", type=float, default=0.5)
    p.add_argument("--rho-cyc-period", type=int, default=5)
    p.add_argument("--balanced-sampler", action=argparse.BooleanOptionalAction, default=True,
                   help="fixed single/multi-tool mix per global batch")
    p.add_argument("--single-per-batch", type=int, default=25,
                   help="single-action problems per global batch of --global-batch-size (rest = multi-action)")
    p.add_argument("--cache-refresh-every", type=int, default=10,
                   help="every N steps, bulk-refresh a fraction of the cache (0 = off, per-entry H staleness only)")
    p.add_argument("--cache-refresh-frac", type=float, default=0.5,
                   help="fraction of ready cache entries refreshed at each bulk refresh (rest kept stale)")
    p.add_argument("--cache-refresh-from-best", action=argparse.BooleanOptionalAction, default=True,
                   help="bulk refresh recomputes q~ from the best-validation checkpoint weights, not the current policy")
    p.add_argument("--save-ds-state", action=argparse.BooleanOptionalAction, default=True,
                   help="also write the DeepSpeed engine state (optimizer/step) into checkpoints/latest for resume")
    return p.parse_args()


# ---------------------------------------------------------------------------

def lr_at(update_num: int, a) -> float:
    if update_num <= a.warmup_steps:
        return a.learning_rate * update_num / a.warmup_steps
    decay_total = max(1, a.lr_decay_steps - a.warmup_steps)
    prog = min(1.0, max(0.0, (update_num - a.warmup_steps) / decay_total))
    return a.min_lr + (a.learning_rate - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def privileged_neg_hinge(s_logits: torch.Tensor, t_logits: torch.Tensor, args):
    """Privileged hard-negative suppression (Welleck et al. 2019-style unlikelihood term,
    referenced against the privileged teacher instead of a fixed negative list). This does
    NOT touch JSD's magnitude -- it is a separate, additive, surgical term over the
    student's OWN top-K candidates only.

    For each response position, let N_t = { v in TopK(p_t) : log p_t(v) - log q_t(v) > gamma
    (and, if neg_hinge_tau_p > 0, p_t(v) > neg_hinge_tau_p) } -- the tokens the unprivileged
    student rates plausible that the SAME model, after seeing the demonstration, rates much
    less plausible. Penalize only that excess:
        L_neg_t = mean_{v in N_t} relu(log p_t(v) - sg(log q_t(v)) - gamma)
    Reuses the exact top-K gather compute_generalized_jsd performs internally (recomputed here
    since that function doesn't expose it) -- no extra forward pass, just cheap indexing on
    logits already computed by the L_cur block. lambda_neg_hinge=0 returns all-zero, so the
    term is an exact no-op when disabled.

    Returns (l_neg_per_position (B,T), n_active_per_position (B,T)) -- caller applies resp_mask.
    """
    if args.lambda_neg_hinge == 0.0:
        z = s_logits.new_zeros(s_logits.shape[:-1])
        return z, z
    k = min(args.topk, s_logits.shape[-1])
    s_lse = torch.logsumexp(s_logits, dim=-1, keepdim=True)
    t_lse = torch.logsumexp(t_logits, dim=-1, keepdim=True)
    s_top, idx = s_logits.topk(k, dim=-1)              # (B, T, k) -- student's own top-K, grad-carrying
    t_top = t_logits.gather(-1, idx)                    # (B, T, k) -- teacher logits at those SAME tokens
    s_logp = s_top - s_lse                               # log p(v), v in TopK(p)  (grad-carrying)
    q_logp = (t_top - t_lse).detach()                    # log q(v), v in TopK(p)  (sg[.])
    margin = s_logp - q_logp - args.neg_hinge_gamma
    active = margin > 0
    if args.neg_hinge_tau_p > 0.0:
        active = active & (s_logp.detach().exp() > args.neg_hinge_tau_p)
    hinge = F.relu(margin) * active.float()
    n_active = active.float().sum(-1)                    # (B, T)
    l_neg = hinge.sum(-1) / n_active.clamp(min=1.0)       # (B, T); 0 where n_active==0 (hinge sum is 0 there too)
    return l_neg, n_active


def refresh_predictions(module, jobs, tokenizer, K, device, step, cache, lmb):
    """jobs: list of (idx, teacher_prompt_ids, yt_ids). Forward `module` (no_grad) on
    [teacher_prompt] + yt and store the top-K prediction + tail for each idx into `cache`."""
    for mb in range(0, len(jobs), lmb):
        sub = jobs[mb:mb + lmb]
        max_tp = max(len(tp) for _, tp, _ in sub)
        max_t = max(len(yt) for _, _, yt in sub)
        rows = [[tokenizer.pad_token_id] * (max_tp - len(tp)) + tp + yt
                + [tokenizer.pad_token_id] * (max_t - len(yt)) for _, tp, yt in sub]
        rt = torch.tensor(rows, dtype=torch.long, device=device)
        with torch.no_grad():
            o = module(input_ids=rt, attention_mask=(rt != tokenizer.pad_token_id), use_cache=False)
            lp = F.log_softmax(o.logits[:, max_tp - 1: max_tp + max_t - 1].float(), dim=-1)
            tk_logp, tk_ids = lp.topk(K, dim=-1)
            tl = tail_logp_from_topk(tk_logp)
        for bi, (idx, _, yt) in enumerate(sub):
            T = len(yt)
            cache.set_predictions(idx, tk_ids[bi, :T], tk_logp[bi, :T], tl[bi, :T], step)


def _truncate_loop(text: str) -> str:
    """Cut at the first exact repeat of an 'Action: ...\\nAction Input: ...' block.
    Legitimate multi-tool calls (same action, different inputs -> different block) are
    kept; degenerate loops that repeat an identical block are truncated before the repeat.
    """
    lines = text.split("\n")
    seen = set()
    out = []
    i = 0
    while i < len(lines):
        a = lines[i].strip()
        if a.startswith("Action:") and i + 1 < len(lines) and lines[i + 1].strip().startswith("Action Input:"):
            block = a + "\n" + lines[i + 1].strip()
            if block in seen:
                break
            seen.add(block)
            out.append(lines[i]); out.append(lines[i + 1])
            i += 2
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def clean_rollout(row, max_p_len, tokenizer, loop_truncate: bool = True, kind: str = "tooluse"):
    ids = row[max_p_len:].tolist()
    if tokenizer.pad_token_id in ids:
        ids = ids[:ids.index(tokenizer.pad_token_id)]
    if tokenizer.eos_token_id in ids:
        ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
    text = tokenizer.decode(ids, skip_special_tokens=False)
    if kind == "mcq":
        if "</answer>" in text:
            ans_idx = text.find("</answer>")
            text = text[:ans_idx + len("</answer>")]
        clean_text = text.strip()
        if "<answer>" in clean_text and "</answer>" not in clean_text:
            clean_text = clean_text + "\n</answer>"
        text = clean_text
    else:
        for sp in ["\nObservation:", "\nAction Result:", "\nAction Results:"]:
            if sp in text:
                text = text[:text.index(sp)]
    if loop_truncate:
        text = _truncate_loop(text)
    ids = tokenizer.encode(text, add_special_tokens=False) or [tokenizer.eos_token_id]
    if not ids or ids[-1] != tokenizer.eos_token_id:
        ids = ids + [tokenizer.eos_token_id]
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def main():
    args = parse_args()
    deepspeed.init_distributed(dist_backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if args.global_batch_size % world != 0:
        raise ValueError(f"global-batch-size {args.global_batch_size} not divisible by world {world}")
    local_batch_size = args.global_batch_size // world

    out_path = Path(args.output)
    if rank == 0:
        (out_path / "checkpoints").mkdir(parents=True, exist_ok=True)
        (out_path / "validation").mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation, local_files_only=True,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    ds_config = json.loads(Path(args.deepspeed).read_text())
    ds_config["optimizer"]["params"]["lr"] = args.learning_rate
    ds_config["train_micro_batch_size_per_gpu"] = 1
    ds_config["gradient_accumulation_steps"] = 1   # manual boundary control
    engine, optimizer, _, _ = deepspeed.initialize(model=model, config=ds_config)

    dataset = TaskDataset(args.data, tokenizer, max_prompt_tokens=args.max_prompt_tokens)
    if args.balanced_sampler:
        sampler = BalancedStratifiedDistributedSampler(
            dataset, num_replicas=world, rank=rank, local_batch_size=local_batch_size,
            single_per_batch=args.single_per_batch, shuffle=True, seed=args.seed)
        if rank == 0 and getattr(sampler, "is_tooluse", False):
            print(f"[method] BalancedSampler: {len(sampler.single_idx)} single / {len(sampler.multi_idx)} multi | "
                  f"per global batch {sampler.s_per_batch} single + {sampler.m_per_batch} multi | "
                  f"{sampler.batches_per_epoch} batches/epoch", flush=True)
    else:
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                     seed=args.seed, drop_last=True)
    dataloader = DataLoader(dataset, batch_size=local_batch_size, sampler=sampler,
                            num_workers=0, collate_fn=lambda x: x)

    cache = TemporalCache(args.cache_topk, args.refresh_interval, args.replace_delta, args.cache_beta)

    def _replace_signature(kind: str, text: str, answer) -> tuple:
        """cheap structural signature for the diversity-aware replacement gate --
        reuses the verifier's own parse, no extra forward pass. MCQ has no action
        structure, so its signature is the predicted letter (still a real, if coarse,
        behavior signature); anything unparsed/empty degrades to () -> beta term cancels."""
        pred = score_response(kind, text, answer).get("pred")
        if kind == "mcq":
            return (str(pred).strip().upper(),) if pred else ()
        return tuple(pred.get("actions", [])) if isinstance(pred, dict) else ()
    # idx -> per-problem tensors, for batch-independent temporal replay
    idx2sp = {it["idx"]: it["student_prompt_ids"] for it in dataset.items}
    idx2gold_ids = {it["idx"]: it["golden_ids"] for it in dataset.items}
    idx2gold_text = {it["idx"]: it["golden_text"] for it in dataset.items}
    idx2ex = {it["idx"]: it["example"] for it in dataset.items}
    idx2ce_mask_start = {it["idx"]: it["ce_mask_start"] for it in dataset.items}
    _all_idx = [it["idx"] for it in dataset.items]

    # per-problem smoothed mean-reward estimate for the adaptive CE weight (rank-local)
    prob_meanr_ema: dict[int, float] = {}

    def _w_ce(pidx: int) -> float:
        if not args.adaptive_ce:
            return 1.0
        s_hat = prob_meanr_ema.get(pidx, 0.0)
        return max(0.0, min(1.0, (args.ce_tau_target - s_hat) / max(1e-6, args.ce_tau_target)))

    def _cache_demo_text(e, pidx):
        # The cached teacher q~ is conditioned on the same hierarchical guidance used for
        # L_cur: a verified stored trajectory conditions on itself, and only an unverified
        # (seed) entry falls back to the reference solution.
        if e is not None and e.get("yt_ids") and float(e.get("r_tilde", 0.0)) >= args.tau_succ:
            return tokenizer.decode(e["yt_ids"], skip_special_tokens=True)
        return idx2gold_text[pidx]

    if rank == 0:
        (out_path / "config.json").write_text(json.dumps(round4({
            **vars(args), "world_size": world, "local_batch_size": local_batch_size,
            "torch_version": torch.__version__, "deepspeed_version": deepspeed.__version__,
        }), indent=2) + "\n")
        _rho_desc = f"{args.rho_cyc_min}->{args.rho_cyc_max}/{args.rho_cyc_period}"
        print(f"[method] temporal={args.temporal} rho={_rho_desc} K={args.cache_topk} "
              f"H={args.refresh_interval} bulk_refresh={args.cache_refresh_frac:.4f}/{args.cache_refresh_every}st"
              f"{'(best)' if args.cache_refresh_from_best else '(cur)'} | "
              f"neg_hinge(lambda/gamma)={args.lambda_neg_hinge}/{args.neg_hinge_gamma} | "
              f"cache_beta={args.cache_beta} lambda_ce={args.lambda_ce} | "
              f"balanced_sampler={args.balanced_sampler}(single/batch={args.single_per_batch}) | "
              f"global_batch={args.global_batch_size} x {args.rollouts} rollouts | world={world}", flush=True)

    job_start = time.monotonic()
    training_elapsed = 0.0
    step = 0
    epoch = 0
    recent = deque(maxlen=10)
    best_val_score, best_step = 0.0, 0

    # ---- Step 0: base-model validation ----
    if args.val_every_steps > 0:
        gc.collect(); torch.cuda.empty_cache(); dist.barrier()
        if rank == 0:
            v0 = out_path / "validation" / "step-0.json"
            print("[method] Step 0 (base model) validation...", flush=True)
            t0 = time.monotonic()
            r0 = run_eval_subprocess(args.model, args.val_data, v0, n=args.val_n, eval_gpu=args.eval_gpu,
                                     gpu_memory_utilization=args.eval_gpu_memory_utilization,
                                     temperature=args.val_temperature, top_p=args.val_top_p,
                                     max_tokens=args.val_max_tokens, seed=args.seed,
                                     eval_max_model_len=args.eval_max_model_len)
            best_val_score = r0.get("avg_at_n", 0.0)
            print(f"[method] Step 0 avg@{args.val_n}: {best_val_score:.4f}% in {time.monotonic()-t0:.4f}s", flush=True)
            with (out_path / "validation_metrics.jsonl").open("a") as h:
                h.write(json.dumps(round4({"step": 0, "avg_at_n": best_val_score, "best_avg_at_n": best_val_score,
                                    "wall_clock_time_s": time.monotonic() - job_start})) + "\n")
        dist.barrier()

    # ---- Pre-seed the temporal cache so L_temp is a live stabilizer from step 1 ----
    if args.temporal and args.cache_seed and args.cache_seed_n > 0:
        engine.module.eval()
        seed_idx = _all_idx[:args.cache_seed_n]
        jobs = []
        for pidx in seed_idx:
            _kind = idx2ex[pidx].get("kind", "tooluse")
            cache.maybe_replace(pidx, idx2gold_ids[pidx], 0.0,
                                sig=_replace_signature(_kind, idx2gold_text[pidx], idx2ex[pidx]["answer"]))
            tp = tokenizer.encode(format_teacher_prompt(tokenizer, idx2ex[pidx], idx2gold_text[pidx]),
                                  add_special_tokens=False)[:args.max_reprompt_tokens]
            jobs.append((pidx, tp, list(idx2gold_ids[pidx])))
        refresh_predictions(engine.module, jobs, tokenizer, args.cache_topk, device, 0, cache, args.loss_micro_batch)
        if rank == 0:
            print(f"[method] Pre-seeded temporal cache: {len(seed_idx)} problems (golden, base model).", flush=True)
        dist.barrier()

    stop_training = False
    while step < args.max_steps and not stop_training:
        sampler.set_epoch(epoch)
        for batch in dataloader:
            if stop_training:
                break
            step_start = time.monotonic()
            update_num = step + 1
            lr = lr_at(update_num, args)

            # ================= 1. On-policy rollouts =================
            engine.module.eval()
            max_p_len = max(len(it["student_prompt_ids"]) for it in batch)
            p_rows = [[tokenizer.pad_token_id] * (max_p_len - len(it["student_prompt_ids"])) + it["student_prompt_ids"]
                      for it in batch]
            # Chunk generation over problems so HF-generate KV memory stays bounded by
            # max_rollout_tokens regardless of batch size; rollout_chunk=0 disables
            # chunking (whole local batch in one generate() call).
            _ch = args.rollout_chunk if args.rollout_chunk and args.rollout_chunk > 0 else len(p_rows)
            gen_rows = []
            with torch.no_grad():
                for c0 in range(0, len(p_rows), _ch):
                    p_tensor = torch.tensor(p_rows[c0:c0 + _ch], dtype=torch.long, device=device)
                    g_out = engine.module.generate(
                        input_ids=p_tensor, attention_mask=(p_tensor != tokenizer.pad_token_id),
                        do_sample=True, temperature=args.temperature, top_p=args.top_p,
                        num_return_sequences=args.rollouts, max_new_tokens=args.max_rollout_tokens,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True,
                    )
                    gen_rows.extend(list(g_out))   # each row: (max_p_len + generated,)
            gen = gen_rows

            groups = []          # per problem: list[(resp_ids, text, score)]
            all_scores = []
            for i, it in enumerate(batch):
                g = []
                for r in range(args.rollouts):
                    ids, txt = clean_rollout(gen[i * args.rollouts + r], max_p_len, tokenizer,
                                             loop_truncate=args.loop_truncate, kind=it.get("kind", "tooluse"))
                    sc = score_response(it["kind"], txt, it["answer"])["score"]
                    g.append((ids, txt, sc))
                    all_scores.append(sc)
                groups.append(g)

            # ================= 1b. adaptive-CE difficulty estimate + items =================
            ce_items = []
            ce_w_sum = 0.0
            for i, it in enumerate(batch):
                g = groups[i]
                mean_r = sum(s for _, _, s in g) / max(1, len(g))
                p_idx = it["idx"]
                if p_idx in prob_meanr_ema:
                    prob_meanr_ema[p_idx] = ((1.0 - args.ce_reward_ema) * prob_meanr_ema[p_idx]
                                            + args.ce_reward_ema * mean_r)
                else:
                    prob_meanr_ema[p_idx] = mean_r
                if args.lambda_ce > 0.0:
                    w = _w_ce(p_idx)
                    ce_w_sum += w
                    _gold = idx2gold_ids[p_idx]
                    _mstart = idx2ce_mask_start[p_idx]
                    if w > 1e-3 and _mstart < len(_gold):   # skip if nothing left to supervise
                        ce_items.append({"sp": it["student_prompt_ids"], "gold": _gold,
                                         "mask_start": _mstart, "w": w})

            # ================= 2. Build L_cur items (per rollout, hierarchical d_p) =================
            cur_items = []
            tier_counts = [0, 0, 0]
            for i, it in enumerate(batch):
                g = groups[i]
                succ = [j for j, (_, _, s) in enumerate(g) if s >= args.tau_succ]
                p_idx = it["idx"]
                cached_txt = None
                if cache.ready(p_idx):
                    cached_txt = tokenizer.decode(cache.get(p_idx)["yt_ids"], skip_special_tokens=True)
                for r, (resp_ids, _, _) in enumerate(g):
                    cand = [j for j in succ if (j != r or not args.dont_reprompt_on_self_success)]
                    if cand:
                        demo_txt, tier = g[cand[0]][1], 0
                    elif cached_txt is not None:
                        demo_txt, tier = cached_txt, 1
                    else:
                        demo_txt, tier = it["golden_text"], 2
                    tier_counts[tier] += 1
                    tp = tokenizer.encode(format_teacher_prompt(tokenizer, it["example"], demo_txt),
                                          add_special_tokens=False)[:args.max_reprompt_tokens]
                    cur_items.append({"sp": it["student_prompt_ids"], "tp": tp, "resp": resp_ids})

            # ================= 3. Build L_temp items -- a random sample FROM THE CACHE =================
            # (batch-independent, so the cached lag is a live stabilizer every step, like EMA)
            temp_items = []
            if args.temporal:
                ready = [i for i, e in cache.store.items() if e.get("q_topk_logp") is not None]
                if ready:
                    rng = random.Random(args.seed * 100003 + step * 17 + rank)
                    _n_replay = max(1, local_batch_size * args.temp_replay_mult)
                    if args.cache_beta > 0.0:
                        replay_idx = diverse_sample(cache, ready, min(_n_replay, len(ready)), rng)
                    else:
                        replay_idx = rng.sample(ready, min(_n_replay, len(ready)))
                    for pidx in replay_idx:
                        e = cache.store[pidx]
                        temp_items.append({"idx": pidx, "sp": idx2sp[pidx], "yt": e["yt_ids"],
                                           "q_ids": e["q_topk_ids"], "q_logp": e["q_topk_logp"],
                                           "q_tail": e["q_tail_logp"]})
            # Sawtooth: rho_cyc_min -> rho_cyc_max over rho_cyc_period steps, then repeat.
            # Set rho_cyc_min == rho_cyc_max for a constant mixing coefficient.
            _ph = (update_num - 1) % max(1, args.rho_cyc_period)
            _frac = _ph / max(1, args.rho_cyc_period - 1)
            _rho = args.rho_cyc_min + (args.rho_cyc_max - args.rho_cyc_min) * _frac
            rho_eff = _rho if (args.temporal and any_global(len(temp_items), device)) else 0.0

            # ================= 4. Loss =================
            engine.module.train()
            engine.zero_grad()
            cur_norm = get_global_token_sum(sum(len(x["resp"]) for x in cur_items), device)
            temp_norm = get_global_token_sum(sum(len(x["yt"]) for x in temp_items), device)
            ce_norm = get_global_token_sum(sum(len(x["gold"]) - x["mask_start"] for x in ce_items), device)
            lmb = args.loss_micro_batch
            n_cur_mb = max(1, (len(cur_items) + lmb - 1) // lmb)
            n_temp_mb = (len(temp_items) + lmb - 1) // lmb if temp_items else 0
            n_ce_mb = (len(ce_items) + lmb - 1) // lmb if ce_items else 0

            l_cur_val = 0.0
            l_temp_val = 0.0
            l_ce_val = 0.0
            l_neg_hinge_val = 0.0
            neg_hinge_active_sum = 0.0
            cur_tok_sum = 0.0

            # --- L_temp micro-batches first (boundary is always the last L_cur mb, which every rank has) ---
            if rho_eff > 0.0 and n_temp_mb > 0:
                for mb in range(n_temp_mb):
                    sub = temp_items[mb * lmb:(mb + 1) * lmb]
                    max_sp = max(len(x["sp"]) for x in sub)
                    max_t = max(len(x["yt"]) for x in sub)
                    s_rows, mask_rows, qi_rows, ql_rows, qt_rows = [], [], [], [], []
                    for x in sub:
                        pad_sp = [tokenizer.pad_token_id] * (max_sp - len(x["sp"]))
                        pad_t = max_t - len(x["yt"])
                        s_rows.append(pad_sp + x["sp"] + x["yt"] + [tokenizer.pad_token_id] * pad_t)
                        mask_rows.append([1.0] * len(x["yt"]) + [0.0] * pad_t)
                        _u = -math.log(args.cache_topk + 1)   # padded positions -> uniform (K+1) simplex (masked out anyway)
                        qi = torch.zeros(max_t, args.cache_topk, dtype=torch.long)
                        ql = torch.full((max_t, args.cache_topk), _u, dtype=torch.float32)
                        qt = torch.full((max_t,), _u, dtype=torch.float32)
                        T = len(x["yt"])
                        qi[:T] = x["q_ids"].long()
                        ql[:T] = x["q_logp"].float()
                        qt[:T] = x["q_tail"].float()
                        qi_rows.append(qi); ql_rows.append(ql); qt_rows.append(qt)

                    s_tensor = torch.tensor(s_rows, dtype=torch.long, device=device)
                    tmask = torch.tensor(mask_rows, dtype=torch.float32, device=device)          # (B, max_t)
                    q_ids = torch.stack(qi_rows).to(device)                                       # (B, max_t, K)
                    q_logp = torch.stack(ql_rows).to(device)
                    q_tail = torch.stack(qt_rows).to(device)                                      # (B, max_t)
                    q_aligned = torch.cat([q_logp, q_tail.unsqueeze(-1)], dim=-1)                 # (B, max_t, K+1)

                    out = engine(input_ids=s_tensor, attention_mask=(s_tensor != tokenizer.pad_token_id),
                                 use_cache=False)
                    s_logits = out.logits[:, max_sp - 1: max_sp + max_t - 1].float()             # (B, max_t, V)
                    s_topk = F.log_softmax(s_logits, dim=-1).gather(-1, q_ids)                    # (B, max_t, K)
                    s_tail = tail_logp_from_topk(s_topk)                                          # (B, max_t)
                    p_aligned = torch.cat([s_topk, s_tail.unsqueeze(-1)], dim=-1)                 # (B, max_t, K+1)

                    jsd = generalized_jsd_logp(p_aligned, q_aligned, alpha=args.alpha)            # (B, max_t)
                    mb_loss = rho_eff * (jsd * tmask).sum() / temp_norm * world
                    engine.set_gradient_accumulation_boundary(False)
                    engine.backward(mb_loss)
                    l_temp_val += ((jsd * tmask).sum() / temp_norm).item()

            # --- adaptive golden-CE micro-batches (boundary stays the last L_cur mb) ---
            if args.lambda_ce > 0.0 and n_ce_mb > 0:
                pad_id = tokenizer.pad_token_id
                for mb in range(n_ce_mb):
                    sub = ce_items[mb * lmb:(mb + 1) * lmb]
                    max_sp = max(len(x["sp"]) for x in sub)
                    max_g = max(len(x["gold"]) for x in sub)
                    s_rows, m_rows, w_rows, tgt_rows = [], [], [], []
                    for x in sub:
                        gpad = max_g - len(x["gold"])
                        s_rows.append([pad_id] * (max_sp - len(x["sp"])) + x["sp"] + x["gold"] + [pad_id] * gpad)
                        # Positions < mask_start are context only and loss-masked; only the
                        # answer span carries cross-entropy gradient.
                        m_rows.append([0.0] * x["mask_start"] + [1.0] * (len(x["gold"]) - x["mask_start"]) + [0.0] * gpad)
                        w_rows.append(x["w"])
                        tgt_rows.append(x["gold"] + [pad_id] * gpad)
                    s_tensor = torch.tensor(s_rows, dtype=torch.long, device=device)
                    gmask = torch.tensor(m_rows, dtype=torch.float32, device=device)              # (B, max_g)
                    w_t = torch.tensor(w_rows, dtype=torch.float32, device=device).unsqueeze(-1)  # (B, 1)
                    tgt = torch.tensor(tgt_rows, dtype=torch.long, device=device)                 # (B, max_g)
                    out = engine(input_ids=s_tensor, attention_mask=(s_tensor != pad_id), use_cache=False)
                    logits = out.logits[:, max_sp - 1: max_sp + max_g - 1].float()                # (B, max_g, V)
                    ce_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                             reduction="none").view(tgt.shape)                     # (B, max_g)
                    weighted = w_t * ce_tok * gmask
                    mb_loss = args.lambda_ce * weighted.sum() / ce_norm * world
                    engine.set_gradient_accumulation_boundary(False)
                    engine.backward(mb_loss)
                    l_ce_val += (weighted.sum() / ce_norm).item()

            # --- L_cur micro-batches (last one is the accumulation boundary) ---
            for mb in range(n_cur_mb):
                sub = cur_items[mb * lmb:(mb + 1) * lmb]
                if not sub:
                    continue
                max_ps = max(len(x["sp"]) for x in sub)
                max_pt = max(len(x["tp"]) for x in sub)
                max_r = max(len(x["resp"]) for x in sub)
                s_rows, t_rows, mask_rows = [], [], []
                for x in sub:
                    rpad = [tokenizer.pad_token_id] * (max_r - len(x["resp"]))
                    s_rows.append([tokenizer.pad_token_id] * (max_ps - len(x["sp"])) + x["sp"] + x["resp"] + rpad)
                    t_rows.append([tokenizer.pad_token_id] * (max_pt - len(x["tp"])) + x["tp"] + x["resp"] + rpad)
                    mask_rows.append([1.0] * len(x["resp"]) + [0.0] * (max_r - len(x["resp"])))

                s_tensor = torch.tensor(s_rows, dtype=torch.long, device=device)
                t_tensor = torch.tensor(t_rows, dtype=torch.long, device=device)
                resp_mask = torch.tensor(mask_rows, dtype=torch.float32, device=device)

                s_out = engine(input_ids=s_tensor, attention_mask=(s_tensor != tokenizer.pad_token_id), use_cache=False)
                s_logits = s_out.logits[:, max_ps - 1: max_ps + max_r - 1].float()
                with torch.no_grad():
                    t_out = engine.module(input_ids=t_tensor, attention_mask=(t_tensor != tokenizer.pad_token_id),
                                          use_cache=False)
                    t_logits = t_out.logits[:, max_pt - 1: max_pt + max_r - 1].float()

                jsd = compute_generalized_jsd(s_logits, t_logits, topk=args.topk, alpha=args.alpha)
                # Hard-negative suppression: separate additive term, does not touch JSD's
                # magnitude. lambda_neg_hinge=0 -> l_neg is all-zero, an exact no-op.
                l_neg, n_active = privileged_neg_hinge(s_logits, t_logits, args)
                mb_loss = (1.0 - rho_eff) * (
                    (jsd + args.lambda_neg_hinge * l_neg) * resp_mask
                ).sum() / cur_norm * world
                engine.set_gradient_accumulation_boundary(mb == n_cur_mb - 1)
                engine.backward(mb_loss)
                l_cur_val += ((jsd * resp_mask).sum() / cur_norm).item()
                l_neg_hinge_val += ((l_neg * resp_mask).sum() / cur_norm).item()
                neg_hinge_active_sum += (n_active * resp_mask).sum().item()
                cur_tok_sum += resp_mask.sum().item()

            for grp in optimizer.param_groups:
                grp["lr"] = lr
            engine.step()
            step = update_num

            # ================= 5. Cache update (replace -> refresh) =================
            bulk_t = 0.0   # time spent in the periodic bulk refresh -- NOT charged to training time
            if args.temporal:
                engine.module.eval()
                refresh_jobs = []   # (p_idx, teacher_prompt_ids, yt_ids)
                for i, it in enumerate(batch):
                    g = groups[i]
                    p_idx = it["idx"]
                    succ = [(j, s) for j, (_, _, s) in enumerate(g) if s >= args.tau_succ]
                    if succ:
                        bj = max(succ, key=lambda z: z[1])[0]
                        cache.maybe_replace(p_idx, g[bj][0], g[bj][2],   # (resp_ids, text, score)
                                            sig=_replace_signature(it["kind"], g[bj][1], it["answer"]))
                    elif args.cache_seed and cache.get(p_idx) is None:
                        cache.maybe_replace(p_idx, it["golden_ids"], 0.0,
                                            sig=_replace_signature(it["kind"], it["golden_text"], it["answer"]))
                    if cache.due(p_idx, step):
                        e = cache.get(p_idx)
                        tp = tokenizer.encode(format_teacher_prompt(tokenizer, it["example"], _cache_demo_text(e, p_idx)),
                                              add_special_tokens=False)[:args.max_reprompt_tokens]
                        refresh_jobs.append((p_idx, tp, list(e["yt_ids"])))

                # also refresh the entries replayed this step that have gone stale
                _seen = {j[0] for j in refresh_jobs}
                for x in temp_items:
                    pidx = x["idx"]
                    if pidx not in _seen and cache.due(pidx, step):
                        tp = tokenizer.encode(
                            format_teacher_prompt(tokenizer, idx2ex[pidx], _cache_demo_text(cache.store[pidx], pidx)),
                            add_special_tokens=False)[:args.max_reprompt_tokens]
                        refresh_jobs.append((pidx, tp, list(cache.store[pidx]["yt_ids"])))
                        _seen.add(pidx)

                if refresh_jobs:
                    refresh_predictions(engine.module, refresh_jobs, tokenizer, args.cache_topk,
                                        device, step, cache, lmb)

                # ---- periodic bulk refresh: every N steps recompute q~ for a
                #      random `cache_refresh_frac` of ready entries, from the best-validation
                #      checkpoint weights (a stable anchor), keeping the rest stale.
                #      This block is excluded from `training_elapsed`.
                if (args.cache_refresh_every > 0 and step % args.cache_refresh_every == 0
                        and step < args.max_steps):
                    _t0 = time.monotonic()
                    ready_idx = [i for i, e in cache.store.items() if e.get("q_topk_logp") is not None]
                    if ready_idx:
                        rng_b = random.Random(args.seed * 911 + step)
                        k_ref = max(1, int(round(len(ready_idx) * args.cache_refresh_frac)))
                        pick = rng_b.sample(ready_idx, min(k_ref, len(ready_idx)))
                        best_dir = out_path / "checkpoints" / "best"
                        use_best = args.cache_refresh_from_best and (best_dir / "config.json").exists()
                        ref_mod = engine.module
                        teacher_tmp = None
                        if use_best:
                            try:
                                gc.collect(); torch.cuda.empty_cache()
                                teacher_tmp = AutoModelForCausalLM.from_pretrained(
                                    str(best_dir), torch_dtype=torch.bfloat16,
                                    attn_implementation=args.attn_implementation, local_files_only=True,
                                ).to(device).eval()
                                ref_mod = teacher_tmp
                            except Exception as _e:
                                print(f"[method] bulk refresh: best-ckpt load failed ({_e}); using current policy", flush=True)
                                teacher_tmp, ref_mod, use_best = None, engine.module, False
                        jobs_b = []
                        for pidx in pick:
                            e = cache.store[pidx]
                            tp = tokenizer.encode(
                                format_teacher_prompt(tokenizer, idx2ex[pidx], _cache_demo_text(e, pidx)),
                                add_special_tokens=False)[:args.max_reprompt_tokens]
                            jobs_b.append((pidx, tp, list(e["yt_ids"])))
                        refresh_predictions(ref_mod, jobs_b, tokenizer, args.cache_topk, device, step, cache, lmb)
                        if teacher_tmp is not None:
                            del teacher_tmp, ref_mod
                            gc.collect(); torch.cuda.empty_cache()
                        if rank == 0:
                            print(f"[method] bulk cache refresh @ s{step}: {len(pick)}/{len(ready_idx)} entries "
                                  f"from {'best@s' + str(best_step) if use_best else 'current policy'} "
                                  f"({time.monotonic() - _t0:.4f}s, untimed)", flush=True)
                    bulk_t = time.monotonic() - _t0

            step_time = time.monotonic() - step_start - bulk_t
            training_elapsed += step_time
            recent.append(step_time)
            wall_clock = time.monotonic() - job_start

            # per-problem solve rate (mean of the group max reward) alongside
            # the diluted all-rollouts mean.
            prob_max = [max((s for _, _, s in g), default=0.0) for g in groups]
            st = torch.tensor([sum(all_scores), float(len(all_scores)), l_cur_val, l_temp_val,
                               float(sum(len(x["resp"]) for x in cur_items)),
                               float(sum(prob_max)), float(len(prob_max)),
                               l_ce_val, ce_w_sum, float(len(batch)), float(len(ce_items)),
                               l_neg_hinge_val, neg_hinge_active_sum, cur_tok_sum], device=device)
            dist.all_reduce(st, op=dist.ReduceOp.SUM)
            mean_reward = (st[0] / st[1]).item()
            g_l_cur = st[2].item()
            g_l_temp = st[3].item()
            total_active = int(st[4].item())
            solve_rate = (st[5] / st[6]).item() if st[6].item() > 0 else 0.0
            g_l_ce = st[7].item()
            mean_w_ce = (st[8] / st[9]).item() if st[9].item() > 0 else 0.0
            ce_active = int(st[10].item())
            # L_neg is already per-token-normalized via cur_norm; n_active is a raw count,
            # so it is normalized here by the global response-token total.
            g_l_neg_hinge = st[11].item()
            g_cur_tok = st[13].item()
            mean_neg_hinge_active = (st[12] / g_cur_tok) if g_cur_tok > 0 else 0.0

            if rank == 0:
                cs = cache.stats()
                rec = {
                    "step": step, "epoch": epoch,
                    "training_time_s": training_elapsed, "wall_clock_time_s": wall_clock,
                    "step_time_s": step_time, "avg10_step_time_s": sum(recent) / len(recent),
                    "reward": mean_reward, "solve_rate": solve_rate,
                    "l_cur": g_l_cur, "l_temp": g_l_temp, "l_ce": g_l_ce, "rho_eff": rho_eff,
                    "mean_w_ce": mean_w_ce, "ce_active": ce_active, "lambda_ce": args.lambda_ce,
                    "active_tokens": total_active, "bulk_refresh_s": bulk_t,
                    "tier_sibling": tier_counts[0], "tier_cache": tier_counts[1], "tier_golden": tier_counts[2],
                    "cache_size": cs["size"], "cache_ready": cs["ready"], "cache_mean_r": cs["mean_r_tilde"],
                    "cache_sig_entropy": cs["sig_entropy"], "cache_n_unique_sigs": cs["n_unique_sigs"],
                    "l_neg_hinge": g_l_neg_hinge, "neg_hinge_active": mean_neg_hinge_active, "lambda_neg_hinge": args.lambda_neg_hinge,
                    "lr": lr,
                }
                with (out_path / "metrics.jsonl").open("a") as h:
                    h.write(json.dumps(round4(rec)) + "\n")
                print(f"[method] Step {step} | t_wall={wall_clock:.0f}s | reward={mean_reward:.4f} solve={solve_rate:.4f} | "
                      f"L_cur={g_l_cur:.4f} L_temp={g_l_temp:.4f} L_ce={g_l_ce:.4f} rho={rho_eff:.3f} | "
                      f"w_ce={mean_w_ce:.3f} ce_active={ce_active} | "
                      f"L_neg={g_l_neg_hinge:.4f} n_active={mean_neg_hinge_active:.2f} | "
                      f"tiers(sib/cache/gold)={tier_counts} | cache={int(cs['ready'])}/{int(cs['size'])} "
                      f"H={cs['sig_entropy']:.3f}/{int(cs['n_unique_sigs'])}uniq | "
                      f"LR={lr:.2e} | {step_time:.1f}s", flush=True)

            # ================= 6. Validation & checkpoint =================
            if rank == 0:
                should_stop = (step >= args.max_steps
                               or training_elapsed >= args.max_training_seconds)
                do_val = args.val_every_steps > 0 and (step % args.val_every_steps == 0 or should_stop)
                ctrl = torch.tensor([1 if do_val else 0, 1 if should_stop else 0], dtype=torch.long, device=device)
            else:
                ctrl = torch.tensor([0, 0], dtype=torch.long, device=device)
            dist.broadcast(ctrl, src=0)
            is_val_step, stop_training = bool(ctrl[0].item()), bool(ctrl[1].item())

            if is_val_step:
                ckpt_dir = out_path / "checkpoints" / "latest"
                if rank == 0:
                    save_checkpoint(engine, tokenizer, ckpt_dir, step, training_elapsed, wall_clock,
                                    cache_state=cache.store)
                # full DeepSpeed engine state (optimizer / step) into latest/ for resume
                if args.save_ds_state and (step % 10 == 0 or stop_training):
                    engine.save_checkpoint(str(ckpt_dir), tag="ds_state",
                                           client_state={"global_step": step,
                                                         "training_time_s": training_elapsed,
                                                         "wall_clock_time_s": wall_clock})
                engine.zero_grad(); gc.collect(); torch.cuda.empty_cache(); dist.barrier()
                if rank == 0:
                    vout = out_path / "validation" / f"step-{step}.json"
                    t0 = time.monotonic()
                    vr = run_eval_subprocess(ckpt_dir, args.val_data, vout, n=args.val_n, eval_gpu=args.eval_gpu,
                                             gpu_memory_utilization=args.eval_gpu_memory_utilization,
                                             temperature=args.val_temperature, top_p=args.val_top_p,
                                             max_tokens=args.val_max_tokens, seed=args.seed,
                                             eval_max_model_len=args.eval_max_model_len)
                    cur_avg = vr.get("avg_at_n", 0.0)
                    q_c, q_t = vr.get("num_correct", 0), vr.get("num_questions", 0)
                    if cur_avg > best_val_score:
                        best_val_score, best_step = cur_avg, step
                        save_checkpoint(engine, tokenizer, out_path / "checkpoints" / "best",
                                        step, training_elapsed, wall_clock,
                                        cache_state=cache.store)
                        print(f"[method] *** NEW BEST avg@{args.val_n}: {cur_avg:.4f}% ({q_c}/{q_t}) at s{step} ***", flush=True)
                    else:
                        print(f"[method] Step {step} avg@{args.val_n}: {cur_avg:.4f}% ({q_c}/{q_t}) "
                              f"[best {best_val_score:.4f}% @ s{best_step}] in {time.monotonic()-t0:.4f}s", flush=True)
                    with (out_path / "validation_metrics.jsonl").open("a") as h:
                        h.write(json.dumps(round4({"step": step, "training_time_s": training_elapsed,
                                            "wall_clock_time_s": wall_clock, "avg_at_n": cur_avg,
                                            "best_avg_at_n": best_val_score, "best_step": best_step,
                                            "num_questions": q_t, "num_correct": q_c})) + "\n")
            dist.barrier()
            if stop_training:
                break
        epoch += 1

    dist.barrier()
    if rank == 0:
        save_checkpoint(engine, tokenizer, out_path / "checkpoints" / "latest",
                        step, training_elapsed, time.monotonic() - job_start, cache_state=cache.store)
    if args.save_ds_state:
        engine.save_checkpoint(str(out_path / "checkpoints" / "latest"), tag="ds_state",
                               client_state={"global_step": step, "training_time_s": training_elapsed,
                                             "wall_clock_time_s": time.monotonic() - job_start})
    if rank == 0:
        print(f"[method] Training complete at step {step}. Best avg@{args.val_n}: {best_val_score:.4f}% @ s{best_step}", flush=True)
    dist.barrier()


def any_global(local_count: int, device: torch.device) -> bool:
    t = torch.tensor([1.0 if local_count > 0 else 0.0], device=device)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item() > 0.0


if __name__ == "__main__":
    main()
