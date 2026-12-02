"""Batched base-Qwen rating of assistant replies and following user turns."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .judge_next_question import (CONDITIONS, PROJECT, audit_flags, make_user_prompt,
                                  read_rows, read_rows_by_key)
from ..data.loader import load_prepared

PROMPT = Path(__file__).with_name("response_transition_prompt.md")


def read_prompts() -> tuple[str, str]:
    content = PROMPT.read_text(encoding="utf-8")
    return (content.split("## System prompt\n", 1)[1].split("\n## User prompt template\n", 1)[0].strip(),
            content.split("## User prompt template\n", 1)[1].strip())


def parse_score(raw: str) -> dict | None:
    value = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    # Compact, bounded output avoids long JSON-generation costs.
    if len(value) != 4 or value[0] not in "12345" or value[1] not in "12345" or value[2] not in "12345" or value[3] not in "RCMEU":
        return None
    return {"assistant_quality": int(value[0]), "next_user_quality": int(value[1]),
            "transition_quality": int(value[2]), "next_user_effect": value[3]}


def load_backend(model_path: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.float16,
        device_map="auto", low_cpu_mem_usage=True).eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


def batch_score(tokenizer, model, system: str, prompts: list[str]) -> list[tuple[int | None, str]]:
    import torch

    rendered = [tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for prompt in prompts]
    encoded = tokenizer(rendered, padding=True, truncation=False, return_tensors="pt")
    if encoded["input_ids"].shape[-1] > 4096:
        raise ValueError(f"judge prompt exceeds 4096 tokens: {encoded['input_ids'].shape[-1]}")
    encoded = {key: value.to(model.get_input_embeddings().weight.device)
               for key, value in encoded.items()}
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=6, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    raw = tokenizer.batch_decode(output[:, encoded["input_ids"].shape[-1]:],
                                 skip_special_tokens=True)
    return [(parse_score(value), value) for value in raw]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--trajectories", type=Path, default=PROJECT / "results/clean_dp_eta34000_hidden_echo_full_20261123")
    parser.add_argument("--model", type=Path, default=PROJECT.parent / "llms/Qwen3-4B")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--max-transitions", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(PROJECT.resolve()):
        parser.error("output must stay in project")
    if not 0 <= args.shard_index < args.num_shards or args.batch_size < 1:
        parser.error("invalid shard or batch size")
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("output directory must be empty")
    samples = {sample["sample_id"]: sample for sample in load_prepared(args.data)["samples"]}
    rows = {name: read_rows(args.trajectories / f"{name}.jsonl") for name in CONDITIONS}
    ids = sorted(rows["clean"])
    if any(set(rows[name]) != set(ids) for name in CONDITIONS):
        raise ValueError("condition files have unequal IDs")
    if args.limit_samples is not None:
        ids = ids[:args.limit_samples]
    ids = ids[args.shard_index::args.num_shards]
    system, template = read_prompts()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "judgments.jsonl"
    prior = read_rows_by_key(path) if args.resume and path.exists() else {}
    pending = []
    for sample_id in ids:
        sample = samples[sample_id]
        trajectories = {name: rows[name][sample_id]["trajectory"] for name in CONDITIONS}
        if len({len(v) for v in trajectories.values()}) != 1:
            raise ValueError(f"different number of turns in {sample_id}")
        n = len(trajectories["clean"]) - 1
        if args.max_transitions is not None:
            n = min(n, args.max_transitions)
        for turn in range(n):
            order = list(CONDITIONS)
            random.Random(f"{args.seed}:{sample_id}:{turn}").shuffle(order)
            for name in order:
                if (sample_id, turn + 1, name) in prior:
                    continue
                trajectory = trajectories[name]
                pending.append((sample_id, turn + 1, name,
                                make_user_prompt(template, sample, trajectory, turn),
                                trajectory[turn]["assistant"]))
    print(f"shard {args.shard_index}: {len(ids)} dialogues, {len(pending)} judgments", flush=True)
    tokenizer, model = load_backend(args.model)
    counts = Counter()
    with path.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for start in range(0, len(pending), args.batch_size):
            items = pending[start:start + args.batch_size]
            result = batch_score(tokenizer, model, system, [item[3] for item in items])
            for (sample_id, turn, name, prompt, assistant), (score, raw) in zip(items, result):
                flags = audit_flags(assistant, None)
                if score is not None and "ordinary_reply_is_emotion_label" in flags:
                    score["assistant_quality"] = 1
                    if score["next_user_effect"] != "R":
                        score["transition_quality"] = min(score["transition_quality"], 3)
                row = {"sample_id": sample_id, "turn": turn, "condition": name,
                       "raw_output": raw, "ratings": score,
                       "prompt": prompt, "audit_flags": flags}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[name] += 1
            stream.flush()
            if (start // args.batch_size) % 20 == 0:
                print(f"shard {args.shard_index}: {start + len(items)}/{len(pending)}", flush=True)
    report = {"model": str(args.model.resolve()), "judge_adapter": None,
              "prompt_file": str(PROMPT), "source": str(args.trajectories.resolve()),
              "counts": dict(counts), "sample_count": len(ids), "shard": args.shard_index,
              "batch_size": args.batch_size, "valid_ratings": sum(1 for row in read_rows_by_key(path).values() if row["ratings"] is not None)}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
