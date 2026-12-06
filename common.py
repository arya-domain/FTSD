"""Shared data structures, formatting, scoring verifiers, and loss math.

Matches official SDPO (arXiv:2601.20802) architecture and hyperparameters:
- Sibling-conditioned teacher prompting: {prompt}\n\nCorrect solution:\n\n{sibling}\n\nCorrectly solve the original question.
- Thinking trace stripping from demonstrations.
- Strict verifier matching verl/utils/reward_score/feedback/tooluse.py.
- Top-100 + tail Generalized JSD (alpha=0.5).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as F


def round4(obj: Any) -> Any:
    """Recursively round every float to 4 decimal places (ints/strings untouched).
    Used to keep all logged numeric values at a constant 4-dp precision."""
    if isinstance(obj, bool):
        return obj
    if hasattr(obj, "item") and callable(obj.item) and (not hasattr(obj, "numel") or obj.numel() == 1):
        return round4(obj.item())
    if hasattr(obj, "tolist") and callable(obj.tolist) and not isinstance(obj, (list, tuple)):
        return round4(obj.tolist())
    if isinstance(obj, float):
        r = round(obj, 4)
        if r == 0.0 and obj != 0.0:      # tiny value (e.g. a learning rate) -> keep 4 significant figures
            return float(f"{obj:.4g}")
        return r
    if isinstance(obj, dict):
        return {k: round4(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round4(v) for v in obj]
    return obj


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_sample_seed(base_seed: int, example_index: int, sample_index: int) -> int:
    return (base_seed + 10007 * example_index + sample_index) & 0x7FFFFFFF


def batches(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


# ---------------------------------------------------------------------------
# Prompt Formatting (Exact SDPO Paper Match)
# ---------------------------------------------------------------------------

def clean_thinking_trace(text: str) -> str:
    """Remove <think>...</think> tags and their content from demonstration text."""
    if not text:
        return ""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def demo_answer_only(text: str) -> str:
    """Trim a demonstration to its verifiable answer content, dropping any reasoning
    preamble. Matches the golden reference's own scope for each task kind: a tool-use
    golden carries only its Action/Action Input block, an MCQ golden carries only its
    answer tag. Applied to every demonstration source (sibling rollout, cached
    trajectory, golden) so the privileged view is not shaped by reasoning text that
    varies with the demo's origin."""
    for marker in ("Action:", "<answer>"):
        idx = text.find(marker)
        if idx != -1:
            return text[idx:]
    return text


def render_student_prompt(tokenizer, example: dict[str, Any]) -> str:
    """Render standard student prompt with Qwen chat template."""
    messages = []
    if example.get("system"):
        messages.append({"role": "system", "content": example["system"]})
    messages.append({"role": "user", "content": example["prompt"]})
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def format_teacher_prompt(tokenizer, example: dict[str, Any], successful_attempt: str) -> str:
    """Render sibling-conditioned teacher prompt matching SDPO actor.yaml:
    {prompt}\n\nCorrect solution:\n\n{successful_previous_attempt}\n\nCorrectly solve the original question.
    """
    clean_sol = demo_answer_only(clean_thinking_trace(successful_attempt))
    reprompt_text = (
        f"{example['prompt']}\n\n"
        f"Correct solution:\n\n"
        f"{clean_sol}\n\n"
        f"Correctly solve the original question."
    )
    messages = []
    if example.get("system"):
        messages.append({"role": "system", "content": example["system"]})
    messages.append({"role": "user", "content": reprompt_text})
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def format_golden_solution(example: dict[str, Any]) -> str:
    """Ground-truth reference in task surface form. Used as the tier-3 guidance
    fallback and to seed the temporal cache. Never a direct train target."""
    if example.get("kind") == "mcq":
        return f"<answer>\n{str(example.get('answer', '')).strip()}\n</answer>"
    ans = example.get("answer", "")
    try:
        ans_list = json.loads(ans) if isinstance(ans, str) else ans
    except Exception:
        ans_list = []
    if not isinstance(ans_list, list):
        ans_list = [ans_list] if ans_list else []
    blocks = []
    for a in ans_list:
        if isinstance(a, dict):
            act = a.get("Action", "")
            inp = a.get("Action_Input", "{}")
            if isinstance(inp, dict):
                inp = json.dumps(inp)
            blocks.append(f"Action: {act}\nAction Input: {inp}")
    body = "\n\n".join(blocks)
    # The reference carries only its verifiable Action/Action Input content. A fixed
    # reasoning line (e.g. "Thought: I will use the available tools ...") would be
    # identical for every problem; reaching the policy through the reference guidance
    # tier, the reference-seeded temporal cache and full-sequence L_ce, it becomes a
    # context-independent attractor and the tool-use policy collapses onto it.
    return body


# ---------------------------------------------------------------------------
# Task Verifiers (Exact SDPO Paper Match)
# ---------------------------------------------------------------------------

def extract_actions(text: str) -> list[str]:
    """Extract all action names after 'Action:' occurrences."""
    return [m.strip() for m in re.findall(r"Action:\s*(\w+)", text)]


def extract_action_inputs(text: str) -> dict[str, Any]:
    """Extract and merge all JSON blocks following 'Action Input:'."""
    json_blocks = re.findall(r"Action Input:\s*({.*?})", text, re.DOTALL)
    combined: dict[str, Any] = {}
    for block in json_blocks:
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                combined.update(parsed)
        except json.JSONDecodeError:
            pass
    return combined


def merge_action_inputs(action_inputs_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge a list of action input dicts into a single dict."""
    combined: dict[str, Any] = {}
    for d in action_inputs_list:
        if isinstance(d, dict):
            combined.update(d)
    return combined


def is_correct_format(text: str) -> bool:
    """Check if text contains expected Action/Action Input format."""
    pattern = re.compile(r"Action:.*?\nAction Input:.*?", re.DOTALL)
    return pattern.search(text) is not None


def tooluse_score(solution: str, ground_truth: Any) -> dict[str, Any]:
    """Exact replication of SDPO verl/utils/reward_score/feedback/tooluse.py."""
    try:
        gt_list = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except (json.JSONDecodeError, TypeError):
        gt_list = ground_truth if isinstance(ground_truth, list) else []

    if not isinstance(gt_list, list):
        gt_list = [gt_list] if gt_list else []

    gt_actions = [item.get("Action", "") for item in gt_list if isinstance(item, dict)]
    gt_action_inputs_list = []
    for item in gt_list:
        if isinstance(item, dict):
            try:
                val = item.get("Action_Input", {})
                parsed = json.loads(val) if isinstance(val, str) else val
                gt_action_inputs_list.append(parsed if isinstance(parsed, dict) else {})
            except (json.JSONDecodeError, TypeError):
                gt_action_inputs_list.append({})
    gt_action_inputs = merge_action_inputs(gt_action_inputs_list)

    pred_actions = extract_actions(solution)
    pred_action_inputs = extract_action_inputs(solution)

    actions_correct = Counter(pred_actions) == Counter(gt_actions)
    action_inputs_correct = pred_action_inputs == gt_action_inputs
    is_correct = actions_correct and action_inputs_correct

    valid_format = is_correct_format(solution)

    return {
        "score": 1.0 if is_correct else 0.0,
        "pred": {"actions": pred_actions, "inputs": pred_action_inputs},
        "incorrect_format": int(not valid_format),
    }


def mcq_score(solution: str, ground_truth: Any) -> dict[str, Any]:
    """Exact replication of SDPO verl/utils/reward_score/feedback/mcq.py with robust format handling."""
    clean_sol = re.sub(r"(<\|im_end\|>|<\|endoftext\|>)+$", "", solution).strip()
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", clean_sol, re.DOTALL)
    pred = match.group(1).strip() if match else ""
    if not pred:
        match_unclosed = re.search(r"<answer>\s*([A-D])\b", clean_sol, re.DOTALL)
        if match_unclosed:
            pred = match_unclosed.group(1).strip()
        else:
            match_letter = re.search(r"\b([A-D])\b", clean_sol)
            pred = match_letter.group(1).strip() if match_letter else ""
    truth = str(ground_truth).strip()
    correct = float(bool(pred) and (pred.upper() == truth.upper()))
    valid_format = bool(re.search(r"<answer>\s*[A-D]\s*</answer>", clean_sol)) or bool(re.search(r"<answer>\s*[A-D]\s*$", clean_sol))
    return {
        "score": correct,
        "pred": pred,
        "incorrect_format": int(not valid_format),
    }


def score_response(kind: str, solution: str, ground_truth: Any) -> dict[str, Any]:
    if kind == "tooluse":
        return tooluse_score(solution, ground_truth)
    if kind == "mcq":
        return mcq_score(solution, ground_truth)
    raise ValueError(f"Unsupported task kind: {kind}")


# ---------------------------------------------------------------------------
# Loss Formulation: Generalized JSD (Exact SDPO Match)
# ---------------------------------------------------------------------------

def add_tail(log_probs: torch.Tensor) -> torch.Tensor:
    """Compute tail log-probability using logsumexp for numerical stability:
    log(1 - sum(p_i)) = log(-expm1(log_s))
    """
    log_s = torch.logsumexp(log_probs, dim=-1, keepdim=True).clamp(max=-1e-7)
    tail_log = torch.log(-torch.expm1(log_s))
    return torch.cat([log_probs, tail_log], dim=-1)


def compute_generalized_jsd(
    student_resp_logits: torch.Tensor,
    teacher_resp_logits: torch.Tensor,
    *,
    topk: int = 100,
    alpha: float = 0.5,
    add_tail_bucket: bool = True,
) -> torch.Tensor:
    """Per-position Generalized JSD divergence over topk + tail bucket.
    student_resp_logits: (B, T, V)
    teacher_resp_logits: (B, T, V)
    Returns: (B, T) divergence per response token.
    """
    k = min(topk, student_resp_logits.shape[-1])
    student_lse = torch.logsumexp(student_resp_logits, dim=-1, keepdim=True)
    teacher_lse = torch.logsumexp(teacher_resp_logits, dim=-1, keepdim=True)

    # Gather top-k logits based on student distribution
    student_top, indices = torch.topk(student_resp_logits, k, dim=-1)
    teacher_top = torch.gather(teacher_resp_logits, -1, indices)

    student_distill = student_top - student_lse
    teacher_distill = teacher_top - teacher_lse

    if add_tail_bucket and k < student_resp_logits.shape[-1]:
        student_distill = add_tail(student_distill)
        teacher_distill = add_tail(teacher_distill)
    else:
        student_distill = student_distill - torch.logsumexp(student_distill, dim=-1, keepdim=True)
        teacher_distill = teacher_distill - torch.logsumexp(teacher_distill, dim=-1, keepdim=True)

    if alpha == 0.0:
        return F.kl_div(student_distill, teacher_distill, reduction="none", log_target=True).sum(-1)
    if alpha == 1.0:
        return F.kl_div(teacher_distill, student_distill, reduction="none", log_target=True).sum(-1)

    # Mixture log probability: log( (1-alpha)*p_s + alpha*p_t )
    mix = torch.logsumexp(
        torch.stack([
            student_distill + math.log1p(-alpha),
            teacher_distill + math.log(alpha)
        ]),
        dim=0,
    )
    kl_teacher = F.kl_div(mix, teacher_distill, reduction="none", log_target=True).sum(-1)
    kl_student = F.kl_div(mix, student_distill, reduction="none", log_target=True).sum(-1)
    return torch.lerp(kl_student, kl_teacher, alpha)


def generalized_jsd_logp(
    p_logp: torch.Tensor,
    q_logp: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Generalized JSD between two ALREADY-ALIGNED log-prob simplices.
    p_logp, q_logp: (..., C) log-probs that each sum to 1 over the last dim
    (e.g. cached top-K + tail bucket). Returns (...,) per-position divergence.
    Used by the temporal replay loss, where the support is the cached top-K (not the
    current student's own top-K), so `compute_generalized_jsd` cannot be used.
    """
    if alpha == 0.0:
        return F.kl_div(p_logp, q_logp, reduction="none", log_target=True).sum(-1)
    if alpha == 1.0:
        return F.kl_div(q_logp, p_logp, reduction="none", log_target=True).sum(-1)
    mix = torch.logsumexp(
        torch.stack([p_logp + math.log1p(-alpha), q_logp + math.log(alpha)]),
        dim=0,
    )
    kl_q = F.kl_div(mix, q_logp, reduction="none", log_target=True).sum(-1)
    kl_p = F.kl_div(mix, p_logp, reduction="none", log_target=True).sum(-1)
    return torch.lerp(kl_p, kl_q, alpha)


def tail_logp_from_topk(topk_logp: torch.Tensor) -> torch.Tensor:
    """log(1 - sum(exp(topk_logp))) per position -> (...,). Pairs with a (..., K)
    tensor of log-probs to form a (..., K+1) simplex."""
    log_s = torch.logsumexp(topk_logp, dim=-1).clamp(max=-1e-7)
    return torch.log(-torch.expm1(log_s))
