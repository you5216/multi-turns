"""Run final 32-way classification for the saved paired two-turn trajectories."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..data.loader import load_prepared

PROJECT = Path(__file__).resolve().parents[3]
WORKSPACE = PROJECT.parent


def inside(path: Path, root: Path) -> Path:
    path = path.resolve()
    path.relative_to(root.resolve())
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--valid-data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    p.add_argument("--input-root", type=Path, default=PROJECT / "results/last_turn_hidden_echo_full_20261130")
    p.add_argument("--output", type=Path, default=PROJECT / "results/last_turn_hidden_echo_classification_20261201")
    p.add_argument("--shard-size", type=int, default=100)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    a = p.parse_args()
    if a.shard_size < 1 or not a.gpus:
        p.error("positive shard size and at least one GPU required")
    output = inside(a.output, PROJECT / "results")
    output.mkdir(parents=True, exist_ok=True)
    count = sum(s["simulation_rounds"] == 2 for s in load_prepared(a.valid_data)["samples"])
    offsets = list(range(0, count, a.shard_size))
    source_completed = 0
    for summary_path in a.input_root.glob("shard_*/summary.json"):
        source_completed += json.loads(summary_path.read_text(encoding="utf-8"))["completed"]
    (output / "run_config.json").write_text(json.dumps({
        "selected_dataset_samples": count,
        "source_completed_trajectories": source_completed,
        "shard_size": a.shard_size,
        "gpus": a.gpus,
        "source_experiment": str(a.input_root.resolve()),
        "classifier": "Qwen3-4B + checkpoint-epoch-02 LoRA; greedy decode",
        "labels": 32,
        "dp_replay": "reapply identical deterministic noise to first question in all arms; additionally to second question in C/D; do not perturb final classification instruction",
        "hidden_echo": "preserve saved branch; no additional correction on final classifier call",
        "accuracy": "strict exact-match; invalid outputs count as incorrect",
    }, indent=2), encoding="utf-8")
    env = dict(os.environ)
    env["HF_HOME"] = str(PROJECT / "cache/huggingface")
    env["PYTHONPATH"] = str(PROJECT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    python = str(PROJECT / "env/.venv/bin/python")

    def worker(index: int, gpu: int):
        gpu_env = {**env, "CUDA_VISIBLE_DEVICES": str(gpu)}
        for offset in offsets[index::len(a.gpus)]:
            shard_out = output / f"shard_{offset:04d}"
            if shard_out.exists() and any(shard_out.iterdir()):
                summary_path = shard_out / "summary.json"
                if summary_path.exists():
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    if summary.get("completed", 0) + summary.get("failed", 0) == summary.get("selected", -1):
                        continue
                raise RuntimeError(f"incomplete output shard exists: {shard_out}")
            cmd = [python, "-m", "multi_turns.evaluation.run_last_turn_hidden_echo_classification",
                   "--data", str(a.valid_data), "--input-root", str(a.input_root),
                   "--output", str(shard_out), "--offset", str(offset),
                   "--limit", str(a.shard_size)]
            with (output / f"shard_{offset:04d}.log").open("w", encoding="utf-8") as stream:
                subprocess.run(cmd, cwd=WORKSPACE, env=gpu_env, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            print(f"gpu {gpu}: completed offset {offset}", flush=True)

    print(f"classifying saved trajectories for {count} selected samples on GPUs {a.gpus}", flush=True)
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures = [pool.submit(worker, i, gpu) for i, gpu in enumerate(a.gpus)]
        for future in futures:
            future.result()
    subprocess.run([python, "-m", "multi_turns.evaluation.analyze_last_turn_hidden_echo_classification",
                    "--input", str(output), "--data", str(a.valid_data)],
                   cwd=WORKSPACE, env=env, check=True)
    print("classification run and summary complete", flush=True)


if __name__ == "__main__":
    main()
