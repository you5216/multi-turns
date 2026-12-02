"""Explore whether answer correction predicts next-turn trajectory divergence."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[3]
TOKEN = re.compile(r"[a-z0-9']+", re.I)


def read_rows(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["sample_id"]
            if key in rows:
                raise ValueError(f"duplicate sample ID in {path}: {key}")
            rows[key] = row
    return rows


def distance(left: str, right: str) -> float:
    def grams(value: str) -> Counter[str]:
        normalized = " ".join(TOKEN.findall(value.lower()))
        return Counter(normalized[index:index + 3]
                       for index in range(max(0, len(normalized) - 2)))
    a, b = grams(left), grams(right)
    a_norm = math.sqrt(sum(count * count for count in a.values()))
    b_norm = math.sqrt(sum(count * count for count in b.values()))
    if not a_norm or not b_norm:
        return 0.0 if a_norm == b_norm else 1.0
    return 1 - sum(count * b[gram] for gram, count in a.items()) / (a_norm * b_norm)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_difference(high: list[dict], low: list[dict], *, seed: int, draws: int) -> list[float]:
    rng = random.Random(seed)
    estimates = []
    by_sample = {}
    for row in [*high, *low]:
        by_sample.setdefault(row["sample_id"], []).append(row)
    ids = list(by_sample)
    for _ in range(draws):
        sampled = [row for _ in ids for row in by_sample[ids[rng.randrange(len(ids))]]]
        sampled_high = [row["next_dp_divergence"] for row in sampled if row["high_signal"]]
        sampled_low = [row["next_dp_divergence"] for row in sampled if not row["high_signal"]]
        if sampled_high and sampled_low:
            estimates.append(mean(sampled_high) - mean(sampled_low))
    estimates.sort()
    return [estimates[int(0.025 * len(estimates))], estimates[int(0.975 * len(estimates))]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--dp", type=Path, required=True)
    parser.add_argument("--hidden-echo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap_draws < 1000:
        parser.error("at least 1000 bootstrap draws are required")
    if not args.output.resolve().is_relative_to(PROJECT.resolve()):
        parser.error(f"output must stay inside {PROJECT}")
    clean, dp, echo = (read_rows(path) for path in (args.clean, args.dp, args.hidden_echo))
    if not (clean.keys() == dp.keys() == echo.keys()):
        raise ValueError("three conditions must have exactly matching sample IDs")
    observations = []
    for sample_id in sorted(clean):
        c, d, e = (rows[sample_id]["trajectory"] for rows in (clean, dp, echo))
        if not (len(c) == len(d) == len(e)):
            raise ValueError(f"round count mismatch: {sample_id}")
        for turn in range(len(c) - 1):
            if not (c[turn]["user"] == d[turn]["user"] == e[turn]["user"]):
                raise ValueError(f"user trajectory differs: {sample_id}, round {turn + 1}")
            observations.append({
                "sample_id": sample_id, "round": turn + 1,
                "correction_signal": distance(d[turn]["assistant"], e[turn]["assistant"]),
                "next_dp_divergence": distance(c[turn + 1]["assistant"], d[turn + 1]["assistant"]),
                "next_echo_divergence": distance(c[turn + 1]["assistant"], e[turn + 1]["assistant"]),
            })
    ordered = sorted(observations, key=lambda row: (row["correction_signal"], row["sample_id"], row["round"]))
    midpoint = len(ordered) // 2
    low, high = ordered[:midpoint], ordered[midpoint:]
    for row in low:
        row["high_signal"] = False
    for row in high:
        row["high_signal"] = True
    summary = {
        "samples": len(clean), "transition_observations": len(ordered),
        "signal_definition": "One minus character-trigram cosine similarity between the same-turn DP and DP+HiddenEcho assistant replies",
        "outcome_definition": "One minus character-trigram cosine similarity of next assistant reply from clean, on fixed user messages",
        "low_signal": {"count": len(low), "mean_signal": mean([x["correction_signal"] for x in low]),
                       "next_dp_divergence": mean([x["next_dp_divergence"] for x in low]),
                       "next_echo_divergence": mean([x["next_echo_divergence"] for x in low])},
        "high_signal": {"count": len(high), "mean_signal": mean([x["correction_signal"] for x in high]),
                        "next_dp_divergence": mean([x["next_dp_divergence"] for x in high]),
                        "next_echo_divergence": mean([x["next_echo_divergence"] for x in high])},
        "high_minus_low_next_dp_divergence_ci": bootstrap_difference(
            high, low, seed=20261127, draws=args.bootstrap_draws),
        "limitations": [
            "Exploratory association, not a causal estimate or validated controller input.",
            "The signal requires two same-turn candidate generations; its inference cost is doubled.",
            "Character-trigram distance misses paraphrases and semantic equivalence.",
            "The confidence interval resamples whole dialogues, preserving within-dialogue dependence.",
            "The current HiddenEcho implementation receives clean embeddings and cannot establish private server-side inference.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
