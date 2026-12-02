"""Merge completed validation shards, then reuse the per-dialogue MSE analyzer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analyze_two_turn_noise_mse import analyze
from .run_two_turn_noise_mse import PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.relative_to(PROJECT.resolve())
    config = json.loads((directory / "worker_0_config.json").read_text())
    expected = list(range(0, config["samples"], config["shard_size"]))
    unfinished = []
    complete = []
    for offset in expected:
        shard = directory / f"shard_{offset:04d}"
        summary_file = shard / "summary.json"
        if not summary_file.exists():
            unfinished.append(offset)
            continue
        summary = json.loads(summary_file.read_text())
        if summary["completed"] + summary["failed"] != summary["selected"]:
            unfinished.append(offset)
        else:
            complete.append(shard)
    if unfinished and not args.allow_partial:
        raise RuntimeError(f"unfinished shard offsets: {unfinished}")
    aggregate = directory / ("aggregate_partial" if unfinished else "aggregate")
    if aggregate.exists():
        raise FileExistsError(f"aggregate already exists: {aggregate}")
    aggregate.mkdir()
    totals = {"selected": 0, "completed": 0, "failed": 0,
              "thinking_valid": 0, "thinking_total": 0, "mse_rows": 0}
    for name in ("trajectories.jsonl", "mse.jsonl", "errors.jsonl"):
        with (aggregate / name).open("w", encoding="utf-8") as output:
            for shard in complete:
                with (shard / name).open(encoding="utf-8") as source:
                    for line in source:
                        output.write(line)
    for shard in complete:
        summary = json.loads((shard / "summary.json").read_text())
        for key in totals:
            totals[key] += summary[key]
    totals.update({"shards_complete": len(complete), "shards_expected": len(expected),
                   "eta": 34000, "clip_norm": 0.974, "answer_tokens": 512})
    (aggregate / "summary.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    result = analyze(aggregate)
    print(json.dumps({"summary": result["run"],
                      "divergent_second_questions": result["divergent_second_questions"]}, indent=2))


if __name__ == "__main__":
    main()
