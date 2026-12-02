"""Summarize paired ordinal next-question quality scores from judge shards."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .judge_next_question import CONDITIONS, PROJECT, audit_flags, effective_score


def score_of(row: dict) -> int | None:
    if "score" in row and "judgment" not in row:
        return row["score"]
    if "effective_score" in row:
        return row["effective_score"]
    judgment = row["judgment"]
    if judgment is None:
        return None
    if "audit_flags" in row:
        return effective_score(judgment, row["audit_flags"])
    return judgment["score"]


def analyze(paths: list[Path], *, draws: int = 2000, seed: int = 20261127) -> dict:
    rows = {}
    by_sample = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["sample_id"], row["turn"], row["condition"]
                if key in rows:
                    raise ValueError(f"duplicate judgment: {key}")
                if row["condition"] not in CONDITIONS:
                    raise ValueError(f"unknown condition: {row['condition']}")
                rows[key] = row
                by_sample[row["sample_id"]][(row["turn"], row["condition"])] = row
    if not rows:
        raise ValueError("no judgment rows")
    incomplete = [(sample_id, turn) for sample_id, sample_rows in by_sample.items()
                  for turn in {turn for turn, _ in sample_rows}
                  if any((turn, condition) not in sample_rows for condition in CONDITIONS)]
    if incomplete:
        raise ValueError(f"incomplete condition triplets: {len(incomplete)}; first={incomplete[0]}")
    distributions = {condition: Counter() for condition in CONDITIONS}
    raw_distributions = {condition: Counter() for condition in CONDITIONS}
    issues = {condition: Counter() for condition in CONDITIONS}
    effects = {condition: Counter() for condition in CONDITIONS}
    audit = {condition: Counter() for condition in CONDITIONS}
    for row in rows.values():
        condition = row["condition"]
        distributions[condition][str(score_of(row))] += 1
        if "score" in row:
            raw_distributions[condition][str(row["score"])] += 1
        if row.get("judgment") is not None:
            issues[condition][row["judgment"]["assistant_issue"]] += 1
            effects[condition][row["judgment"]["next_message_effect"]] += 1
        audit[condition].update(row.get("audit_flags", []))
    pairs = {}
    rng = random.Random(seed)
    for a, b in (("clean", "dp"), ("clean", "dp_hidden_echo"),
                 ("dp", "dp_hidden_echo")):
        paired = []
        for sample_id, sample_rows in by_sample.items():
            turns = {turn for turn, _ in sample_rows}
            for turn in turns:
                x, y = sample_rows.get((turn, a)), sample_rows.get((turn, b))
                if x is not None and y is not None and score_of(x) is not None \
                        and score_of(y) is not None:
                    paired.append((sample_id, turn, score_of(x), score_of(y)))
        if not paired:
            raise ValueError(f"no valid paired scores: {a}, {b}")
        outcomes = Counter("better" if y > x else "worse" if y < x else "equal"
                           for _, _, x, y in paired)
        differences = Counter(str(y - x) for _, _, x, y in paired)
        sample_diffs = defaultdict(list)
        for sample_id, _, x, y in paired:
            sample_diffs[sample_id].append(y - x)
        ids = sorted(sample_diffs)
        estimates = []
        for _ in range(draws):
            sample = [ids[rng.randrange(len(ids))] for _ in ids]
            values = [v for sample_id in sample for v in sample_diffs[sample_id]]
            estimates.append(sum(values) / len(values))
        estimates.sort()
        pairs[f"{b}_minus_{a}"] = {
            "paired_transitions": len(paired), "paired_dialogues": len(ids),
            "better_equal_worse": dict(outcomes), "score_differences": dict(differences),
            "mean_difference_descriptive_only": sum(y - x for _, _, x, y in paired) / len(paired),
            "dialogue_bootstrap_mean_difference_95ci": [
                estimates[int(0.025 * draws)], estimates[int(0.975 * draws)]],
        }
    return {"judgments": len(rows), "dialogues": len(by_sample),
            "score_distributions": {k: dict(v) for k, v in distributions.items()},
            "raw_score_distributions": {k: dict(v) for k, v in raw_distributions.items()},
            "assistant_issues": {k: dict(v) for k, v in issues.items()},
            "next_message_effects": {k: dict(v) for k, v in effects.items()},
            "audit_flags": {k: dict(v) for k, v in audit.items()}, "pairs": pairs,
            "caveat": "These are base-Qwen judge ratings of existing closed-loop trajectories. They are descriptive, not causal. An assistant failure alone never caps the next-message score: judge the response-to-next-message transition, including appropriate clarification or repair. Assistant failure flags are reported separately. Assistant issues and next-message effects are not model-rated as separate fields in concise-score runs."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(PROJECT.resolve()):
        parser.error("output must stay inside project")
    report = analyze(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
