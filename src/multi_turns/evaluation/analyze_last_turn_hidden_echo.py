"""Summarize the paired last-turn HiddenEcho diagnostic without discarding failures."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path,
                   default=PROJECT / "results/last_turn_hidden_echo_full_20261130")
    a = p.parse_args()
    root = a.input.resolve()
    root.relative_to((PROJECT / "results").resolve())
    shards = sorted(root.glob("shard_*/summary.json"))
    if not shards and (root / "summary.json").exists():
        shards = [root / "summary.json"]
    if not shards:
        p.error("no completed or partial shards found")
    selected = completed = failed = replay_completed = replay_failed = 0
    valid = defaultdict(int)
    mse_sum = defaultdict(float)
    mse_count = defaultdict(int)
    for path in shards:
        summary = json.loads(path.read_text(encoding="utf-8"))
        selected += summary["selected"]
        completed += summary["completed"]
        failed += summary["failed"]
        replay_completed += summary["replay_completed"]
        replay_failed += summary["replay_failed"]
        for arm, count in summary["valid_by_arm"].items():
            valid[arm] += count
        mse_path = path.parent / "mse.jsonl"
        if mse_path.exists():
            for line in mse_path.open(encoding="utf-8"):
                row = json.loads(line)
                key = (row["arm"], row["stage"], row["layer"])
                mse_sum[key] += row["mse"]
                mse_count[key] += 1
    result = {"shards_with_summary": len(shards), "selected": selected,
              "completed": completed, "failed": failed,
              "valid_by_arm": dict(valid), "replay_completed": replay_completed,
              "replay_failed": replay_failed,
              "checkpoint_objective_warning": "original HiddenEcho learned emotion labels, not conversational replies"}
    (root / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (root / "mse_by_layer.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("arm", "stage", "layer", "samples", "mean_mse"))
        for arm, stage, layer in sorted(mse_sum):
            key = (arm, stage, layer)
            writer.writerow((arm, stage, layer, mse_count[key],
                             mse_sum[key] / mse_count[key]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
