"""Compute paired correctness transitions for matched evaluation outputs."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from ..data.loader import load_prepared


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]


def read_correctness(path: Path, expected_by_id: dict[str, str], labels: set[str]) -> dict[str, bool]:
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            sample_id = record["sample_id"]
            if sample_id in result:
                raise ValueError(f"duplicate sample_id in {path}: {sample_id}")
            raw = record["classification"]["raw_output"].strip()
            result[sample_id] = raw in labels and raw == expected_by_id[sample_id]
    return result


def exact_mcnemar_p(discordant_a: int, discordant_b: int) -> float:
    n = discordant_a + discordant_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(discordant_a, discordant_b) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def compare(name: str, a: dict[str, bool], b: dict[str, bool], *, seed: int,
            bootstrap_samples: int) -> dict:
    if a.keys() != b.keys():
        raise ValueError(f"paired outputs do not have matching sample IDs: {name}")
    ids = sorted(a)
    a_only = sum(a[sample_id] and not b[sample_id] for sample_id in ids)
    b_only = sum(not a[sample_id] and b[sample_id] for sample_id in ids)
    differences = [int(b[sample_id]) - int(a[sample_id]) for sample_id in ids]
    rng = random.Random(seed)
    boot = []
    for _ in range(bootstrap_samples):
        boot.append(sum(differences[rng.randrange(len(ids))] for _ in ids) / len(ids))
    boot.sort()
    lo = boot[int(0.025 * bootstrap_samples)]
    hi = boot[min(bootstrap_samples - 1, int(0.975 * bootstrap_samples))]
    return {
        "comparison": name,
        "count": len(ids),
        "a_accuracy": sum(a.values()) / len(ids),
        "b_accuracy": sum(b.values()) / len(ids),
        "accuracy_delta_b_minus_a": sum(differences) / len(ids),
        "paired_bootstrap_95_ci": [lo, hi],
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "both_correct": sum(a[sample_id] and b[sample_id] for sample_id in ids),
        "both_wrong": sum(not a[sample_id] and not b[sample_id] for sample_id in ids),
        "mcnemar_exact_two_sided_p": exact_mcnemar_p(a_only, b_only),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--dp", type=Path, required=True)
    parser.add_argument("--dp-hidden-echo", type=Path, required=True)
    parser.add_argument("--dp-name", default="dp",
                        help="Human-readable name for the --dp condition")
    parser.add_argument("--dp-hidden-echo-name", default="dp_hidden_echo",
                        help="Human-readable name for the --dp-hidden-echo condition")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()
    if args.bootstrap_samples < 1000:
        parser.error("--bootstrap-samples must be at least 1000")
    if not args.output.resolve().is_relative_to(PROJECT.resolve()):
        parser.error(f"output must be inside {PROJECT}")

    samples = load_prepared(args.data)["samples"]
    expected_by_id = {sample["sample_id"]: sample["final_classification"]["expected_label"]
                      for sample in samples}
    labels = {label for sample in samples
              for label in sample["final_classification"]["allowed_labels"]}
    clean = read_correctness(args.clean, expected_by_id, labels)
    dp = read_correctness(args.dp, expected_by_id, labels)
    hidden_echo = read_correctness(args.dp_hidden_echo, expected_by_id, labels)
    if not (clean.keys() == dp.keys() == hidden_echo.keys()):
        raise ValueError("conditions have different sample coverage")
    if not clean.keys() <= expected_by_id.keys():
        raise ValueError("results contain sample IDs absent from the selected data")

    report = {
        "sample_count": len(clean),
        "data": str(args.data.resolve()),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "comparisons": [
            compare(f"clean_to_{args.dp_name}", clean, dp, seed=args.seed,
                    bootstrap_samples=args.bootstrap_samples),
            compare(f"{args.dp_name}_to_{args.dp_hidden_echo_name}", dp, hidden_echo,
                    seed=args.seed + 1,
                    bootstrap_samples=args.bootstrap_samples),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
