"""Compare joint reply/next-user ratings by condition and paired transition."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .judge_next_question import CONDITIONS, PROJECT

DIMENSIONS = ("assistant_quality", "next_user_quality", "transition_quality")


def analyze(paths: list[Path], *, draws: int = 2000, seed: int = 20261127) -> dict:
    rows = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["sample_id"], row["turn"], row["condition"]
                if key in rows:
                    raise ValueError(f"duplicate rating: {key}")
                rows[key] = row
    ids = {(sample, turn) for sample, turn, _ in rows}
    incomplete = [key for key in ids if any((*key, condition) not in rows for condition in CONDITIONS)]
    if incomplete:
        raise ValueError(f"incomplete triplets: {len(incomplete)}")
    invalid = [key for key, row in rows.items() if row["ratings"] is None]
    if invalid:
        raise ValueError(f"invalid ratings: {len(invalid)}, first {invalid[0]}")
    output = {"judgments": len(rows), "paired_transitions": len(ids),
              "paired_dialogues": len({sample for sample, _ in ids}),
              "conditions": {}, "pairwise": {}, "first_transition_pairwise": {},
              "flagged_reply_transitions": {}, "reply_change_next_user": {}}
    for condition in CONDITIONS:
        subset = [row for row in rows.values() if row["condition"] == condition]
        output["conditions"][condition] = {
            "n": len(subset),
            "means": {dim: sum(row["ratings"][dim] for row in subset) / len(subset) for dim in DIMENSIONS},
            "distributions": {dim: dict(Counter(str(row["ratings"][dim]) for row in subset)) for dim in DIMENSIONS},
            "effects": dict(Counter(row["ratings"]["next_user_effect"] for row in subset)),
            "flags": dict(Counter(flag for row in subset for flag in row["audit_flags"])),
        }
        flagged = [row for row in subset if row["audit_flags"]]
        output["flagged_reply_transitions"][condition] = {
            "n": len(flagged),
            "next_user_mean": sum(row["ratings"]["next_user_quality"] for row in flagged) / len(flagged) if flagged else None,
            "transition_mean": sum(row["ratings"]["transition_quality"] for row in flagged) / len(flagged) if flagged else None,
            "effects": dict(Counter(row["ratings"]["next_user_effect"] for row in flagged)),
        }
    output["cross_dimension"] = {}
    for condition in CONDITIONS:
        subset = [row for row in rows.values() if row["condition"] == condition]
        output["cross_dimension"][condition] = {}
        for label, chosen in (("assistant_low_1_2", [r for r in subset if r["ratings"]["assistant_quality"] <= 2]),
                              ("assistant_high_4_5", [r for r in subset if r["ratings"]["assistant_quality"] >= 4])):
            output["cross_dimension"][condition][label] = {
                "n": len(chosen),
                "next_user_mean": sum(r["ratings"]["next_user_quality"] for r in chosen) / len(chosen) if chosen else None,
                "transition_mean": sum(r["ratings"]["transition_quality"] for r in chosen) / len(chosen) if chosen else None,
                "effects": dict(Counter(r["ratings"]["next_user_effect"] for r in chosen)),
            }
    rng = random.Random(seed)
    for a, b in (("clean", "dp"), ("clean", "dp_hidden_echo"), ("dp", "dp_hidden_echo")):
        label = f"{b}_minus_{a}"
        output["pairwise"][label] = {}
        output["reply_change_next_user"][label] = {}
        for group, predicate in (("reply_worse", lambda d: d < 0),
                                 ("reply_equal", lambda d: d == 0),
                                 ("reply_better", lambda d: d > 0)):
            selected = []
            for sample, turn in ids:
                left, right = rows[sample, turn, a]["ratings"], rows[sample, turn, b]["ratings"]
                if predicate(right["assistant_quality"] - left["assistant_quality"]):
                    selected.append((right["next_user_quality"] - left["next_user_quality"],
                                     right["transition_quality"] - left["transition_quality"]))
            output["reply_change_next_user"][label][group] = {
                "n": len(selected),
                "next_user_mean_delta": sum(x for x, _ in selected) / len(selected) if selected else None,
                "transition_mean_delta": sum(y for _, y in selected) / len(selected) if selected else None,
                "next_user_better_equal_worse": dict(Counter("better" if x > 0 else "worse" if x < 0 else "equal" for x, _ in selected)),
            }
        for dim in DIMENSIONS:
            diffs = defaultdict(list)
            for sample, turn in ids:
                diffs[sample].append(rows[sample, turn, b]["ratings"][dim] - rows[sample, turn, a]["ratings"][dim])
            keys = sorted(diffs)
            estimates = []
            for _ in range(draws):
                picked = [keys[rng.randrange(len(keys))] for _ in keys]
                vals = [value for sample in picked for value in diffs[sample]]
                estimates.append(sum(vals) / len(vals))
            estimates.sort()
            all_diffs = [value for values in diffs.values() for value in values]
            output["pairwise"][label][dim] = {
                "mean_delta": sum(all_diffs) / len(all_diffs),
                "dialogue_bootstrap_95ci": [estimates[int(.025 * draws)], estimates[int(.975 * draws)]],
                "better_equal_worse": dict(Counter("better" if d > 0 else "worse" if d < 0 else "equal" for d in all_diffs)),
            }
            first = [rows[sample, 1, b]["ratings"][dim] - rows[sample, 1, a]["ratings"][dim]
                     for sample, turn in ids if turn == 1]
            output["first_transition_pairwise"].setdefault(label, {})[dim] = {
                "n": len(first), "mean_delta": sum(first) / len(first) if first else None,
                "better_equal_worse": dict(Counter("better" if d > 0 else "worse" if d < 0 else "equal" for d in first)),
            }
    output["caveat"] = ("Joint base-Qwen ratings of existing closed-loop trajectories are exploratory and descriptive, not causal. "
                         "Answer-label failures are rule-capped on assistant and transition dimensions; next-user quality remains independent.")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(PROJECT.resolve()):
        parser.error("output must stay within project")
    result = analyze(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"judgments": result["judgments"], "paired_transitions": result["paired_transitions"],
                      "means": {k: v["means"] for k, v in result["conditions"].items()}}, indent=2))


if __name__ == "__main__":
    main()
