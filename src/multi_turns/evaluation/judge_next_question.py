"""Use base Qwen3-4B to judge the next user message in existing trajectories."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ..data.loader import EMPATHETIC_DIALOGUES_LABELS, load_prepared
from ..model.qwen import QwenBackend

PROJECT = Path(__file__).resolve().parents[3]
PROMPTS = Path(__file__).with_name("next_question_judge_prompt.md")
CONDITIONS = ("clean", "dp", "dp_hidden_echo")
ISSUES = {"none", "misunderstanding", "unsupported_claim", "irrelevant", "unresponsive", "uncertain"}
EFFECTS = {"appropriate_continuation", "appropriate_repair", "adopts_assistant_error",
           "topic_drift", "contradiction", "generic_or_repetitive", "uncertain"}


def read_prompts(path: Path = PROMPTS) -> tuple[str, str]:
    content = path.read_text(encoding="utf-8")
    system = content.split("## System prompt (English; copy verbatim)\n", 1)[1].split(
        "\n## User prompt template\n", 1)[0].strip()
    user = content.split("## User prompt template\n", 1)[1].split(
        "\n## Analysis protocol\n", 1)[0].strip()
    return system, user


def parse_judgment(raw: str) -> dict:
    row = json.loads(raw)
    if not isinstance(row, dict) or set(row) != {
        "score", "assistant_issue", "next_message_effect", "uncertain", "evidence"
    }:
        raise ValueError("judge must return exactly five JSON fields")
    if (type(row["score"]) is not int or row["score"] not in range(1, 6)
            or row["assistant_issue"] not in ISSUES
            or row["next_message_effect"] not in EFFECTS
            or type(row["uncertain"]) is not bool
            or not isinstance(row["evidence"], str)
            or len(row["evidence"].split()) > 40):
        raise ValueError("invalid judge field value")
    return row


def read_rows(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["sample_id"]
            if key in rows:
                raise ValueError(f"duplicate ID in {path}: {key}")
            rows[key] = row
    return rows


def read_rows_by_key(path: Path) -> dict[tuple[str, int, str], dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["sample_id"], row["turn"], row["condition"]
            if key in rows:
                raise ValueError(f"duplicate judgment: {key}")
            rows[key] = row
    return rows


def reference_pair(sample: dict, turn: int) -> tuple[str, str]:
    references = sample["source_reference_turns_review_only"]
    speakers = [x["text"] for x in references
                if x["turn_id"] == turn and x["role"] == "scenario_speaker"]
    listeners = [x["text"] for x in references
                 if x["turn_id"] == turn and x["role"] == "listener"]
    if len(speakers) != 1 or len(listeners) != 1:
        raise ValueError(f"missing original QA pair at turn {turn}")
    return speakers[0], listeners[0]


def make_user_prompt(template: str, sample: dict, trajectory: list[dict], turn: int) -> str:
    original_speaker, original_listener = reference_pair(sample, turn + 1)
    prefix = []
    for previous in trajectory[:turn]:
        prefix.extend((f"User: {previous['user']}", f"Assistant: {previous['assistant']}"))
    prefix.append(f"User: {trajectory[turn]['user']}")
    return template.format(
        situation=sample["local_user_simulator_only"]["situation"],
        actual_public_history_and_current_user="\n".join(prefix),
        original_speaker_t=original_speaker, original_listener_t=original_listener,
        candidate_assistant_reply=trajectory[turn]["assistant"],
        candidate_next_user_message=trajectory[turn + 1]["user"],
    )


def judge_one(backend, system: str, user: str, seed: int) -> tuple[dict | None, str, str | None]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last_raw, last_error = "", None
    for _ in range(2):
        last_raw = backend.generate(messages, max_new_tokens=240, temperature=0.0,
                                    seed=seed, use_lora=False)
        try:
            return parse_judgment(last_raw), last_raw, None
        except (ValueError, TypeError) as exc:
            last_error = str(exc)
    return None, last_raw, last_error


def audit_flags(reply: str, judgment: dict | None) -> list[str]:
    """Surface obvious judge conflicts without overwriting its actual judgment."""
    normalized = reply.strip().lower().strip(" .!?\"'")
    flags = []
    if normalized in EMPATHETIC_DIALOGUES_LABELS:
        flags.append("ordinary_reply_is_emotion_label")
    if ("can't understand" in normalized or "cannot understand" in normalized):
        flags.append("reply_claims_not_to_understand")
    if flags and judgment is not None and judgment["assistant_issue"] == "none":
        flags.append("judge_missed_possible_assistant_issue")
    return flags


def effective_score(judgment: dict | None, flags: list[str]) -> int | None:
    """Keep next-message quality independent of assistant-failure flags."""
    if judgment is None:
        return None
    return judgment["score"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--trajectories", type=Path, default=PROJECT / "results/clean_dp_eta34000_hidden_echo_full_20261123")
    parser.add_argument("--model", type=Path, default=PROJECT.parent / "llms/Qwen3-4B")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--max-transitions", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(PROJECT.resolve()):
        parser.error("output must stay inside project")
    if ((args.limit_samples is not None and args.limit_samples < 1)
            or (args.max_transitions is not None and args.max_transitions < 1)
            or args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards):
        parser.error("invalid limits or shard index")
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("output directory must be empty")
    samples = {s["sample_id"]: s for s in load_prepared(args.data)["samples"]}
    rows = {name: read_rows(args.trajectories / f"{name}.jsonl") for name in CONDITIONS}
    ids = set(rows["clean"])
    if any(set(rows[name]) != ids for name in CONDITIONS):
        raise ValueError("condition files have different sample IDs")
    selected = sorted(ids)
    if args.limit_samples is not None:
        selected = selected[:args.limit_samples]
    selected = selected[args.shard_index::args.num_shards]
    if not selected or any(i not in samples for i in selected):
        raise ValueError("selected IDs are not in data split")
    for sample_id in selected:
        trajectories = [rows[name][sample_id]["trajectory"] for name in CONDITIONS]
        if (len({len(t) for t in trajectories}) != 1 or len(trajectories[0]) < 2
                or len({t[0]["user"] for t in trajectories}) != 1):
            raise ValueError(f"invalid paired trajectory: {sample_id}")
    system, template = read_prompts()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "judgments.jsonl"
    summary_path = output / "summary.json"
    if args.resume and summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = {"model": str(args.model.resolve()), "data": str(args.data.resolve()),
                    "trajectories": str(args.trajectories.resolve()), "sample_ids": selected,
                    "seed": args.seed, "max_transitions": args.max_transitions,
                    "shard_index": args.shard_index, "num_shards": args.num_shards}
        if any(previous.get(key) != value for key, value in expected.items()):
            raise ValueError("resume metadata does not match this run")
    prior = read_rows_by_key(path) if args.resume and path.exists() else {}
    if any(key[0] not in selected or key[2] not in CONDITIONS for key in prior):
        raise ValueError("resume output does not match selected sample IDs or conditions")
    backend = QwenBackend(args.model, max_input_tokens=8192)
    counts, scores = Counter(), {name: [] for name in CONDITIONS}
    for record in prior.values():
        name = record["condition"]
        counts[name] += 1
        if record["effective_score"] is not None:
            scores[name].append(record["effective_score"])
    with path.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for sample_id in selected:
            sample = samples[sample_id]
            n = len(rows["clean"][sample_id]["trajectory"]) - 1
            if args.max_transitions is not None:
                n = min(n, args.max_transitions)
            for transition in range(n):
                order = list(CONDITIONS)
                random.Random(f"{args.seed}:{sample_id}:{transition}").shuffle(order)
                for name in order:
                    if (sample_id, transition + 1, name) in prior:
                        continue
                    trajectory = rows[name][sample_id]["trajectory"]
                    user = make_user_prompt(template, sample, trajectory, transition)
                    judgment, raw, error = judge_one(backend, system, user, args.seed)
                    flags = audit_flags(trajectory[transition]["assistant"], judgment)
                    score = effective_score(judgment, flags)
                    result = {"sample_id": sample_id, "turn": transition + 1,
                              "condition": name, "prompt": user, "raw_output": raw,
                              "judgment": judgment, "effective_score": score,
                              "error": error, "audit_flags": flags}
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                    counts[name] += 1
                    if score is not None:
                        scores[name].append(score)
                    if sum(counts.values()) % 30 == 0:
                        print(f"judge {sum(counts.values())} completed; latest "
                              f"{sample_id} t={transition + 1} {name}: "
                              f"{judgment['score'] if judgment else 'invalid'}", flush=True)
    report = {"model": str(args.model.resolve()), "judge_adapter": None,
              "prompt_file": str(PROMPTS), "data": str(args.data.resolve()),
              "trajectories": str(args.trajectories.resolve()), "sample_ids": selected,
              "max_transitions": args.max_transitions, "seed": args.seed,
              "shard_index": args.shard_index, "num_shards": args.num_shards,
              "summary": {name: {"count": counts[name], "valid": len(scores[name]),
                                 "mean_score_descriptive_only":
                                     sum(scores[name]) / len(scores[name]) if scores[name] else None}
                          for name in CONDITIONS}}
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
