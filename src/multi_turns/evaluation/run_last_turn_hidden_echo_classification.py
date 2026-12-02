"""Continue the paired two-turn experiment with a clean final classification call."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .run_two_turn_noise_mse import Probe, PROJECT, PACKAGE, WORKSPACE, write_jsonl
from ..conversation.prompts import classification_messages
from ..data.loader import load_prepared
from ..conversation.runner import call_seed


ARMS = {
    "A_first_dp": (False, False),
    "B_first_dp_echo": (False, True),
    "C_both_dp": (True, False),
    "D_both_dp_echo": (True, True),
}


@torch.inference_mode()
def classify(probe, messages, sample_id, noisy_second, seed):
    """Greedy final classification; DP is replayed only on prior user turns."""
    ids, clean, spans = probe.encode(messages)
    user_indices = sorted(spans)
    if len(user_indices) != 3:
        raise ValueError(f"expected two dialogue questions plus final classifier, got {len(user_indices)}")
    keys = {
        user_indices[0]: f"{sample_id}:user-utterance:0",
        user_indices[1]: f"{sample_id}:user-utterance:1",
    }
    chosen = user_indices[:2] if noisy_second else user_indices[:1]
    embeddings = probe.perturb(clean, spans, keys, chosen)
    masked = ids.clone()
    for index in chosen:
        masked[0, spans[index]] = probe.tok.eos_token_id
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output = probe.model.generate(
        input_ids=masked,
        inputs_embeds=embeddings,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=32,
        do_sample=False,
        pad_token_id=probe.tok.pad_token_id or probe.tok.eos_token_id,
    )
    generated = output[0, ids.shape[1]:].tolist()
    raw = probe.tok.decode(generated, skip_special_tokens=False)
    text = probe.tok.decode(generated, skip_special_tokens=True).strip()
    return {"raw": raw, "text": text,
            "terminated": bool(generated) and generated[-1] in {
                probe.tok.eos_token_id, probe.tok.convert_tokens_to_ids("<|im_end|>")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    p.add_argument("--input-root", type=Path, default=PROJECT / "results/last_turn_hidden_echo_full_20261130")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    p.add_argument("--adapter", type=Path, default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    p.add_argument("--eta", type=float, default=34000)
    p.add_argument("--clip-norm", type=float, default=0.974)
    p.add_argument("--max-prompt-tokens", type=int, default=3072)
    p.add_argument("--log-every", type=int, default=10)
    a = p.parse_args()

    root = a.output.resolve()
    root.relative_to((PROJECT / "results").resolve())
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing nonempty output: {root}")
    root.mkdir(parents=True, exist_ok=True)

    samples = [s for s in load_prepared(a.data)["samples"] if s["simulation_rounds"] == 2]
    random.Random(a.seed).shuffle(samples)
    samples = samples[a.offset:a.offset + a.limit]
    source = a.input_root / f"shard_{a.offset:04d}" / "trajectories.jsonl"
    trajectories = {}
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            trajectories[row["sample_id"]] = row
    expected_ids = {s["sample_id"] for s in samples}
    missing = expected_ids - trajectories.keys()
    samples = [s for s in samples if s["sample_id"] in trajectories]

    probe_args = argparse.Namespace(
        model=a.model, adapter=a.adapter, hidden_echo=None, eta=a.eta,
        clip_norm=a.clip_norm, max_prompt_tokens=a.max_prompt_tokens,
        enable_thinking=False, answer_tokens=32,
    )
    probe = Probe(probe_args)
    summary = {
        "selected": len(samples), "source_missing": len(missing), "completed": 0, "failed": 0,
        "correct": {arm: 0 for arm in ARMS}, "valid_exact_label": {arm: 0 for arm in ARMS},
        "protocol": "append dataset's fixed 32-label classifier to each saved branch; greedy decode; replay DP on prior dialogue questions with same per-utterance keys; classification prompt is clean; no additional HiddenEcho call",
        "hidden_echo_scope": "the existing B/D branch's second ordinary answer only",
        "source_shard": str(source), "elapsed_seconds": 0.0,
    }
    started = time.monotonic()
    with (root / "classifications.jsonl").open("w", encoding="utf-8") as out, \
         (root / "errors.jsonl").open("w", encoding="utf-8") as err:
        for number, sample in enumerate(samples, 1):
            sid = sample["sample_id"]
            trajectory = trajectories[sid]
            gold = sample["final_classification"]["expected_label"]
            labels = set(sample["final_classification"]["allowed_labels"])
            result = {"sample_id": sid, "gold": gold, "arms": {}}
            try:
                first = trajectory["first_turn"]
                second_question = trajectory["second_question"]
                for arm, (noisy_second, _used_echo_in_turn_two) in ARMS.items():
                    branch = trajectory["branches"][arm]
                    history = [
                        {"role": "user", "content": first["user"]},
                        {"role": "assistant", "content": first["answer"]},
                        {"role": "user", "content": second_question},
                        {"role": "assistant", "content": branch["answer"]},
                    ]
                    messages = classification_messages(
                        history, sample["final_classification"]["question"])
                    seed = call_seed(a.seed, sid, f"classification:{arm}", 3)
                    try:
                        prediction = classify(probe, messages, sid, noisy_second, seed)
                        pred_text = prediction["text"]
                        exact = pred_text if pred_text in labels else None
                        correct = exact == gold
                        result["arms"][arm] = {
                            **prediction, "prediction": exact,
                            "correct": correct, "branch_answer_valid": branch["valid"],
                        }
                        summary["correct"][arm] += int(correct)
                        summary["valid_exact_label"][arm] += int(exact is not None)
                    except (ValueError, RuntimeError, torch.OutOfMemoryError) as exc:
                        result["arms"][arm] = {"error": str(exc), "prediction": None,
                                               "correct": False,
                                               "branch_answer_valid": branch["valid"]}
                        write_jsonl(err, {"sample_id": sid, "arm": arm, "error": str(exc)})
                summary["completed"] += 1
                write_jsonl(out, result)
            except (KeyError, ValueError, RuntimeError) as exc:
                summary["failed"] += 1
                write_jsonl(err, {"sample_id": sid, "phase": "sample", "error": str(exc)})
            if number % a.log_every == 0 or number == len(samples):
                summary["elapsed_seconds"] = round(time.monotonic() - started, 2)
                (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"{number}/{len(samples)} completed={summary['completed']} failed={summary['failed']}", flush=True)


if __name__ == "__main__":
    main()
