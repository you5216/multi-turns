"""Reuse the existing HiddenEcho checkpoint in paired validation shards."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..data.loader import load_prepared

PROJECT = Path(__file__).resolve().parents[3]
PACKAGE = PROJECT / "src/multi_turns"
WORKSPACE = PROJECT.parent


def inside(path: Path, root: Path) -> Path:
    path = path.resolve()
    path.relative_to(root.resolve())
    return path


def completed(directory: Path) -> bool:
    summary = directory / "summary.json"
    if not summary.exists():
        return False
    data = json.loads(summary.read_text(encoding="utf-8"))
    return data["completed"] + data["failed"] == data["selected"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--valid-data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    p.add_argument("--output", type=Path, default=PROJECT / "results/last_turn_hidden_echo_full_20261130")
    p.add_argument("--shard-size", type=int, default=100)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    p.add_argument("--answer-tokens", type=int, default=256)
    p.add_argument("--use-existing-checkpoint", type=Path,
                   default=PACKAGE / "model/checkpoint/hidden_echo_eta34000_20261123/checkpoint-epoch-01")
    a = p.parse_args()
    if a.shard_size < 1 or a.answer_tokens < 1 or not a.gpus:
        p.error("positive shard size, token budget, and at least one GPU required")
    output = inside(a.output, PROJECT / "results")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = a.use_existing_checkpoint.resolve()
    checkpoint.relative_to((PACKAGE / "model/checkpoint").resolve())
    env = dict(os.environ)
    env["HF_HOME"] = str(PROJECT / "cache/huggingface")
    env["PYTHONPATH"] = str(PROJECT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    python = str(PROJECT / "env/.venv/bin/python")
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"existing HiddenEcho checkpoint missing: {checkpoint}")
    config = json.loads((checkpoint / "training_config.json").read_text(encoding="utf-8"))
    if (config.get("dp_eta") != 34000.0
            or config.get("dp_max_embedding_norm") != 0.974
            or Path(config.get("lora_adapter", "")).resolve() !=
               (PACKAGE / "model/checkpoint/checkpoint-epoch-02").resolve()):
        raise RuntimeError("checkpoint failed eta, clipping, or assistant LoRA validation")
    count = sum(s["simulation_rounds"] == 2
                for s in load_prepared(a.valid_data)["samples"])
    offsets = list(range(0, count, a.shard_size))
    (output / "run_config.json").write_text(json.dumps({
        "selected": count, "shard_size": a.shard_size, "gpus": a.gpus,
        "checkpoint": str(checkpoint), "answer_tokens": a.answer_tokens,
        "aligned_mse": True, "thinking_enabled": False,
        "checkpoint_objective": config.get("objective"),
        "interpretation": "diagnostic of original checkpoint; training task differs from conversation continuation"},
        indent=2), encoding="utf-8")

    def worker(index: int, gpu: int):
        gpu_env = {**env, "CUDA_VISIBLE_DEVICES": str(gpu)}
        for offset in offsets[index::len(a.gpus)]:
            shard = output / f"shard_{offset:04d}"
            if completed(shard):
                continue
            if shard.exists() and any(shard.iterdir()):
                raise RuntimeError(f"incomplete shard requires inspection: {shard}")
            cmd = [python, "-m", "multi_turns.evaluation.run_last_turn_hidden_echo",
                   "--data", str(a.valid_data), "--hidden-echo", str(checkpoint),
                   "--output", str(shard), "--offset", str(offset),
                   "--limit", str(a.shard_size), "--answer-tokens", str(a.answer_tokens),
                   "--aligned-mse", "--log-every", "10"]
            with (output / f"shard_{offset:04d}.log").open("w") as stream:
                subprocess.run(cmd, cwd=WORKSPACE, env=gpu_env,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            print(f"gpu {gpu}: completed {offset + 1}-{min(offset + a.shard_size, count)}/{count}", flush=True)

    print(f"evaluating {count} validation samples on GPUs {a.gpus}", flush=True)
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures = [pool.submit(worker, index, gpu) for index, gpu in enumerate(a.gpus)]
        for future in futures:
            future.result()
    print("all shards completed", flush=True)


if __name__ == "__main__":
    main()
