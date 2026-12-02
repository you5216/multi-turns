"""Generate paired next-user turns after swapping only the first assistant reply."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ..conversation.prompts import simulator_messages
from ..conversation.runner import call_seed
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend
from .judge_next_question import CONDITIONS, PROJECT, read_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--source", type=Path, default=PROJECT / "results/clean_dp_eta34000_hidden_echo_full_20261123")
    parser.add_argument("--model", type=Path, default=PROJECT.parent / "llms/Qwen3-4B")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--base-seed", type=int, default=20261111)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(PROJECT.resolve()):
        parser.error("output must stay within project")
    if args.samples < 1 or args.output.exists():
        parser.error("samples must be positive and output must not exist")
    samples = {s["sample_id"]: s for s in load_prepared(args.data)["samples"]}
    source = {condition: read_rows(args.source / f"{condition}.jsonl") for condition in CONDITIONS}
    ids = sorted(set.intersection(*(set(source[c]) for c in CONDITIONS)) & samples.keys())
    ids = [sid for sid in ids if samples[sid]["simulation_rounds"] >= 2]
    selected = random.Random(args.seed).sample(ids, min(args.samples, len(ids)))
    backend = QwenBackend(args.model, max_input_tokens=8192)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, sid in enumerate(selected, 1):
            sample = samples[sid]
            first = sample["initial_user_message"]
            for condition in CONDITIONS:
                reply = source[condition][sid]["trajectory"][0]["assistant"]
                history = [{"role": "user", "content": first},
                           {"role": "assistant", "content": reply}]
                next_user = backend.generate(
                    simulator_messages(sample, history), max_new_tokens=128,
                    temperature=0.7, seed=call_seed(args.base_seed, sid, "simulator", 2),
                    use_lora=False).strip()
                if not next_user:
                    raise ValueError(f"empty next user message: {sid}, {condition}")
                stream.write(json.dumps({"sample_id": sid, "condition": condition,
                    "first_user": first, "assistant_reply": reply, "next_user": next_user,
                    "simulator_seed": call_seed(args.base_seed, sid, "simulator", 2),
                    "simulator_adapter": None}, ensure_ascii=False) + "\n")
            stream.flush()
            if index % 10 == 0:
                print(f"{index}/{len(selected)} samples", flush=True)


if __name__ == "__main__":
    main()
