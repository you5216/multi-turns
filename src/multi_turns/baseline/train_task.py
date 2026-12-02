"""Task-adapt a pretrained SnD or GAN-DP corrector for multi-turn emotion labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..model.qwen import QwenBackend
from ..privacy.dchi import UserMessageDP
from ..privacy.encoding import PromptTooLong
from .common import (CHECKPOINT_ROOT, PROJECT, checked_output, correct_embeddings,
                     load_module, save_module)
from .gan_dp.model import Generator
from .hidden_echo.train import encode_training_sample
from .snd.model import SnDDenoiser
from .training_data import load_train_samples


def train(args) -> None:
    if args.method == "snd":
        raise ValueError("SnD is trained on paired assistant output states; do not run input-side task adaptation")
    output = checked_output(args.output_dir)
    if not args.train_data.is_file() or not args.model.is_dir() or not args.adapter.is_dir():
        raise ValueError("training data, base model, and LoRA adapter must exist")
    if not args.input_checkpoint.is_dir():
        raise ValueError(f"pretrained baseline checkpoint does not exist: {args.input_checkpoint}")
    method = args.method
    constructor = SnDDenoiser if method == "snd" else Generator
    corrector, source_config = load_module(args.input_checkpoint, method, constructor)
    if float(source_config["dp_eta"]) != args.dp_eta:
        raise ValueError("pretrained baseline eta does not match task-training eta")
    if source_config["max_embedding_norm"] != args.max_embedding_norm:
        raise ValueError("pretrained baseline clip norm does not match task training")
    if Path(source_config["assistant_lora"]).resolve() != args.adapter.resolve():
        raise ValueError("pretrained baseline assistant LoRA does not match task training")
    if Path(source_config["base_model"]).resolve() != args.model.resolve():
        raise ValueError("pretrained baseline base model does not match task training")
    samples = load_train_samples(args.train_data, args.limit_train_samples)

    torch.manual_seed(args.seed)
    backend = QwenBackend(args.model, adapter_path=args.adapter,
                          dp_max_embedding_norm=args.max_embedding_norm)
    for parameter in backend.model.parameters():
        parameter.requires_grad_(False)
    if corrector.embedding_size != backend.model.config.hidden_size:
        raise ValueError("baseline embedding width does not match Qwen3")
    corrector.to(backend.input_device).train()
    optimizer = torch.optim.AdamW(corrector.parameters(), lr=args.learning_rate)
    dp = UserMessageDP(args.dp_eta)
    output.mkdir(parents=True, exist_ok=True)
    metrics = []
    for epoch in range(1, args.epochs + 1):
        count = skipped = 0
        loss_total = 0.0
        optimizer.zero_grad(set_to_none=True)
        for sample in samples:
            try:
                clean, noisy, labels, attention_mask = encode_training_sample(
                    backend.tokenizer, backend.model, sample, dp, args.max_embedding_norm,
                    max_input_tokens=args.max_input_tokens,
                )
            except PromptTooLong:
                skipped += 1
                continue
            corrected = correct_embeddings(corrector, clean, noisy,
                                           source_config["max_chunk_tokens"], method=method)
            result = backend.model(inputs_embeds=corrected, attention_mask=attention_mask,
                                   labels=labels, use_cache=False)
            (result.loss / args.gradient_accumulation_steps).backward()
            count += 1
            loss_total += float(result.loss.detach())
            if count % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(corrector.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if count % args.log_every == 0:
                print(json.dumps({"epoch": epoch, "samples": count,
                                  "task_loss": loss_total / count}), flush=True)
        if count == 0:
            raise ValueError("no training samples fit within the input limit")
        if count % args.gradient_accumulation_steps:
            scale = args.gradient_accumulation_steps / (count % args.gradient_accumulation_steps)
            for parameter in corrector.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            torch.nn.utils.clip_grad_norm_(corrector.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        config = dict(source_config)
        config.pop("discriminator_checkpoint", None)
        config.update({"phase": "task_adapted", "task_epoch": epoch,
                       "source_checkpoint": str(args.input_checkpoint.resolve()),
                       "task_train_data": str(args.train_data.resolve()),
                       "task_sample_count": count, "task_skipped_count": skipped,
                       "task_loss": loss_total / count,
                       "objective": "causal cross-entropy on final emotion label; assistant frozen"})
        save_module(corrector, output / f"checkpoint-epoch-{epoch:02d}", config)
        metrics.append({"epoch": epoch, "samples": count, "skipped": skipped,
                        "task_loss": loss_total / count})
        print(json.dumps(metrics[-1]), flush=True)
    with (output / "training_metrics.jsonl").open("w", encoding="utf-8") as stream:
        for row in metrics:
            stream.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("snd", "gan_dp"), required=True)
    parser.add_argument("--input-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/train/emp_train.json")
    parser.add_argument("--model", type=Path, default=PROJECT.parent / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path, default=CHECKPOINT_ROOT / "checkpoint-epoch-02")
    parser.add_argument("--dp-eta", type=float, default=34000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--max-input-tokens", type=int, default=8192)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--limit-train-samples", type=int)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    if min(args.dp_eta, args.max_embedding_norm, args.max_input_tokens,
           args.gradient_accumulation_steps, args.learning_rate,
           args.epochs, args.log_every) <= 0:
        parser.error("numeric training settings must be positive")
    if args.limit_train_samples is not None and args.limit_train_samples < 1:
        parser.error("sample limit must be positive")
    train(args)


if __name__ == "__main__":
    main()
