"""vLLM avg@n validator, usable as CLI or imported by train.py."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from common import (
    batches,
    load_jsonl,
    render_student_prompt,
    round4,
    score_response,
    sha256_file,
    stable_sample_seed,
)


def _sampling_params(args, seed: int):
    from vllm import SamplingParams

    stop = ["</answer>"] if args.kind == "mcq" else ["\nObservation:", "\nAction Result:", "\nAction Results:"]
    return SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=seed,
        stop=stop,
        include_stop_str_in_output=(args.kind == "mcq"),
    )


def evaluate(
    model: str | Path,
    task: str | Path,
    out: str | Path,
    *,
    n: int = 16,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tokens: int | None = None,
    seed: int = 42,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 4096,
    batch_size: int = 4,
    num_shards: int = 1,
    shard_id: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    from vllm import LLM

    task_path = Path(task)
    if task_path.is_dir():
        task_path = task_path / "test.json"
    examples = load_jsonl(task_path)
    if limit is not None:
        examples = examples[:limit]
    if not examples:
        raise ValueError(f"No examples found in {task_path}")

    kind = examples[0]["kind"]
    if max_tokens is None:
        max_tokens = 512 if kind == "tooluse" else 1024

    args = argparse.Namespace(
        kind=kind,
        n=n,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )

    selected = [(i, ex) for i, ex in enumerate(examples) if i % num_shards == shard_id]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompts = [render_student_prompt(tokenizer, ex) for _, ex in selected]

    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()

    engine = None
    target_max_len = max_model_len
    for attempt in range(3):
        try:
            engine = LLM(
                model=str(model),
                tokenizer=str(model),
                tensor_parallel_size=tensor_parallel_size,
                dtype="bfloat16",
                trust_remote_code=True,
                enable_prefix_caching=True,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=target_max_len,
                enforce_eager=True,
                seed=seed,
            )
            break
        except Exception as e:
            if attempt == 2:
                raise
            print(f"[val] shard {shard_id}/{num_shards} LLM init attempt {attempt+1} failed: {e}. Retrying with fallback...", flush=True)
            target_max_len = min(target_max_len, 2048)
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(2.0)

    started = time.time()
    records = []
    for prompt_batch in batches(list(range(len(prompts))), batch_size):
        request_params = [
            _sampling_params(args, stable_sample_seed(seed, selected[i][0], 0))
            for i in prompt_batch
        ]
        outputs = engine.generate(
            [prompts[i] for i in prompt_batch], request_params, use_tqdm=False
        )
        for local_i, output in zip(prompt_batch, outputs):
            global_i, example = selected[local_i]
            samples = []
            for candidate in output.outputs:
                scored = score_response(kind, candidate.text, example["answer"])
                samples.append({"text": candidate.text, **scored})
            records.append({
                "index": global_i,
                "idx": example.get("idx", global_i),
                "score": sum(x["score"] for x in samples) / len(samples),
                "samples": samples,
            })
        correct = sum(x["score"] for x in records)
        print(
            f"[val] shard {shard_id}/{num_shards}: {len(records)}/{len(selected)} "
            f"avg@{n}={100 * correct / max(1, len(records)):.4f}%",
            flush=True,
        )

    del engine
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()

    result = {
        "schema_version": 1,
        "model": str(Path(model).resolve()),
        "task": str(task_path.resolve()),
        "task_sha256": sha256_file(task_path),
        "kind": kind,
        "n": n,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "num_examples_total": len(examples),
        "num_shards": num_shards,
        "shard_id": shard_id,
        "num_questions": len(records),
        "num_correct": sum(sum(s["score"] for s in r["samples"]) for r in records),
        "num_samples": sum(len(r["samples"]) for r in records),
        "avg_at_n": 100 * sum(r["score"] for r in records) / max(1, len(records)),
        "elapsed_s": time.time() - started,
        "records": records,
    }

    out_path = Path(out)
    if num_shards > 1:
        out_path = Path(f"{out}.shard{shard_id}of{num_shards}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(round4(result), indent=2) + "\n")
    print(f"[val] wrote {out_path} avg@{n}={result['avg_at_n']:.4f}%")
    return result


def merge_shards(output: str | Path, count: int) -> dict[str, Any]:
    output = Path(output)
    shards = []
    for i in range(count):
        p = Path(f"{output}.shard{i}of{count}.json")
        if p.exists():
            try:
                shards.append(json.loads(p.read_text()))
            except Exception as e:
                print(f"[val] Warning: Failed reading {p}: {e}", flush=True)
    if not shards:
        raise ValueError(f"No valid shard files found for {output}")
    records = [record for shard in shards for record in shard.get("records", [])]
    records.sort(key=lambda item: item["index"])
    merged = {key: value for key, value in shards[0].items() if key != "records"}
    merged.update({
        "num_shards": count,
        "num_examples_total": max(shard.get("num_examples_total", len(records)) for shard in shards),
        "num_questions": len(records),
        "num_correct": sum(sum(s["score"] for s in r["samples"]) for r in records),
        "num_samples": sum(len(r["samples"]) for r in records),
        "avg_at_n": 100 * sum(r["score"] for r in records) / max(1, len(records)),
        "elapsed_s": max(shard.get("elapsed_s", 0) for shard in shards),
        "records": records,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(round4(merged), indent=2) + "\n")
    print(f"[val] merged {len(shards)}/{count} shards -> {output}; avg@{merged['n']}={merged['avg_at_n']:.4f}% ({merged['num_correct']}/{merged['num_samples']})", flush=True)
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="vLLM avg@n Validator")
    parser.add_argument("--model", required=True, help="Path to checkpoint or model")
    parser.add_argument("--task", required=True, help="Path to test JSONL")
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Optional question limit for testing")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        args.model,
        args.task,
        args.out,
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        batch_size=args.batch_size,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
