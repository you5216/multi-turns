"""Unlabelled multi-turn prompts for embedding-denoiser training."""

from __future__ import annotations

from pathlib import Path

from ..conversation.prompts import ANSWERER_SYSTEM
from ..data.loader import load_prepared
from ..privacy.encoding import PromptTooLong
from .common import PROJECT, checked_output, protected_spans


def training_prompts(sample: dict):
    """Yield all speaker-prefix prompts and the unlabeled final prompt."""
    messages = [{"role": "system", "content": ANSWERER_SYSTEM}]
    keys = {}
    user_index = 0
    for turn in sample["source_reference_turns_review_only"]:
        role = "user" if turn["role"] == "scenario_speaker" else "assistant"
        index = len(messages)
        messages.append({"role": role, "content": turn["text"]})
        if role == "user":
            keys[index] = f"{sample['sample_id']}:user-utterance:{user_index}"
            user_index += 1
            yield list(messages), dict(keys)
    messages.append({"role": "user", "content": sample["final_classification"]["question"]})
    yield list(messages), dict(keys)


def validate_training_args(args) -> tuple[Path, list[dict]]:
    output = checked_output(args.output_dir)
    for path in (args.train_data,):
        if not path.is_file():
            raise ValueError(f"training data does not exist: {path}")
    for path in (args.model, args.adapter):
        if not path.is_dir():
            raise ValueError(f"model or adapter does not exist: {path}")
    if min(args.dp_eta, args.epochs, args.max_chunk_tokens,
           args.max_input_tokens, args.log_every) <= 0:
        raise ValueError("eta, epochs, token limits and logging interval must be positive")
    if args.max_embedding_norm <= 0:
        raise ValueError("max_embedding_norm must be positive")
    samples = load_train_samples(args.train_data, args.limit_train_samples)
    return output, samples


def load_train_samples(path: Path, limit: int | None = None) -> list[dict]:
    data = load_prepared(path)
    source_split = data["metadata"].get("source_split")
    if source_split != "train" or any(
            sample.get("source", {}).get("split") != "train" for sample in data["samples"]):
        raise ValueError("baseline training requires the train split")
    samples = data["samples"][:limit] if limit else data["samples"]
    if not samples:
        raise ValueError("no training samples selected")
    if any("source_reference_turns_review_only" not in sample for sample in samples):
        raise ValueError("training data needs source reference turns")
    return samples


def encoded_prompts(samples, backend, eta: float, max_input_tokens: int,
                    max_chunk_tokens: int):
    """Yield clean/noisy protected spans; source labels never enter the prompts."""
    for sample in samples:
        for messages, keys in training_prompts(sample):
            try:
                _, clean, noisy = backend._encode_with_dp(
                    messages, keys, eta, max_input_tokens=max_input_tokens)
            except PromptTooLong:
                continue
            spans = protected_spans(clean, noisy, max_chunk_tokens)
            if spans:
                yield sample["sample_id"], clean, noisy, spans


def common_arguments(parser) -> None:
    package = Path(__file__).resolve().parents[1]
    parser.add_argument("--train-data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/train/emp_train.json")
    parser.add_argument("--model", type=Path, default=PROJECT.parent / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path, default=package / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dp-eta", type=float, default=34000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--max-chunk-tokens", type=int, default=128)
    parser.add_argument("--max-input-tokens", type=int, default=8192)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--limit-train-samples", type=int)
    parser.add_argument("--seed", type=int, default=20261123)


def checkpoint_config(args, method: str, architecture: dict, epoch: int,
                      prompt_count: int) -> dict:
    return {"method": method, "architecture": architecture,
            "max_chunk_tokens": args.max_chunk_tokens,
            "base_model": str(args.model.resolve()),
            "assistant_lora": str(args.adapter.resolve()),
            "train_data": str(args.train_data.resolve()),
            "dp_eta": args.dp_eta,
            "max_embedding_norm": args.max_embedding_norm,
            "epoch": epoch, "prompt_count": prompt_count,
            "seed": args.seed}
