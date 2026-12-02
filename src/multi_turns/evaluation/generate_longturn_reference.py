"""Generate clean closed-loop trajectories for every three/four-turn test dialogue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..conversation.runner import CleanCondition, run_sample
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, nargs="+", default=[
        PROJECT / "dataset/EmpatheticDialogues_prepared/test/emp_3turns_test.json",
        PROJECT / "dataset/EmpatheticDialogues_prepared/test/emp_4turns_test.json",
    ])
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path, default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(PROJECT.resolve()):
        parser.error("output must stay inside project")
    if args.output.exists():
        parser.error("output already exists")
    by_id = {}
    for path in args.files:
        for sample in load_prepared(path)["samples"]:
            key = sample["sample_id"]
            if key not in by_id or sample["simulation_rounds"] > by_id[key]["simulation_rounds"]:
                by_id[key] = sample
    samples = list(by_id.values())
    if any(sample["simulation_rounds"] < 3 for sample in samples):
        raise ValueError("reference generator accepts only long-turn samples")
    backend = QwenBackend(args.model, adapter_path=args.adapter)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, sample in enumerate(samples, 1):
            row = run_sample(sample, backend, CleanCondition(), condition_name="clean",
                             base_seed=args.seed, simulator_use_lora=False)
            stream.write(json.dumps(row, ensure_ascii=False) + chr(10))
            stream.flush()
            if index % 10 == 0 or index == len(samples):
                print(f"clean reference {index}/{len(samples)}", flush=True)


if __name__ == "__main__":
    main()
