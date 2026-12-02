"""Launch the locked two-turn validation experiment in resumable shards."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from ..data.loader import load_prepared

PROJECT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "results/two_turn_noise_mse_full_20261129")
    parser.add_argument("--shard-size", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wait-existing", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(PROJECT.resolve())
    if args.shard_size < 1:
        parser.error("shard-size must be positive")
    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        parser.error("worker-index must be between zero and workers-1")
    count = sum(sample["simulation_rounds"] == 2
                for sample in load_prepared(args.data)["samples"])
    output.mkdir(parents=True, exist_ok=True)
    (output / f"worker_{args.worker_index}_config.json").write_text(json.dumps({
        "samples": count, "shard_size": args.shard_size, "gpu": args.gpu,
        "worker_index": args.worker_index, "workers": args.workers,
        "data": str(args.data), "answer_tokens": 512,
        "max_replay_tokens": 2200, "seed": 20261129,
    }, indent=2), encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["HF_HOME"] = str(PROJECT / "cache/huggingface")
    src = str(PROJECT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    for shard_index, offset in enumerate(range(0, count, args.shard_size)):
        if shard_index % args.workers != args.worker_index:
            continue
        directory = output / f"shard_{offset:04d}"
        summary = directory / "summary.json"
        if summary.exists():
            status = json.loads(summary.read_text(encoding="utf-8"))
            if status["completed"] + status["failed"] == status["selected"]:
                continue
            if not args.wait_existing:
                raise RuntimeError(f"incomplete shard requires inspection: {directory}")
        if directory.exists():
            if not args.wait_existing:
                raise RuntimeError(f"untracked shard output requires inspection: {directory}")
            while True:
                if summary.exists():
                    status = json.loads(summary.read_text(encoding="utf-8"))
                    if status["completed"] + status["failed"] == status["selected"]:
                        print(f"observed completed shard {offset}", flush=True)
                        break
                time.sleep(30)
            continue
        cmd = [str(PROJECT / "env/.venv/bin/python"), "-m",
               "multi_turns.evaluation.run_two_turn_noise_mse",
               "--data", str(args.data), "--offset", str(offset),
               "--limit", str(args.shard_size), "--answer-tokens", "512",
               "--max-replay-tokens", "2200", "--output", str(directory)]
        with (output / f"shard_{offset:04d}.log").open("w", encoding="utf-8") as log:
            subprocess.run(cmd, cwd=PROJECT.parent, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        print(f"finished {offset + 1}–{min(offset + args.shard_size, count)} / {count}", flush=True)


if __name__ == "__main__":
    main()
