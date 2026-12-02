"""Pretrain and adversarially train GAN-DP on multi-turn protected tokens."""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from ...model.qwen import QwenBackend
from ..common import save_module
from ..training_data import (checkpoint_config, common_arguments, encoded_prompts,
                             validate_training_args)
from .model import Discriminator, Generator


def train(args) -> None:
    output, samples = validate_training_args(args)
    if args.pretrain_epochs < 0:
        raise ValueError("pretrain_epochs cannot be negative")
    torch.manual_seed(args.seed)
    backend = QwenBackend(args.model, adapter_path=args.adapter,
                          dp_max_embedding_norm=args.max_embedding_norm)
    width = backend.model.config.hidden_size
    generator = Generator(width, args.hidden_size, args.num_layers,
                          args.num_heads).to(backend.input_device)
    discriminator = Discriminator(width).to(backend.input_device)
    g_optimizer = torch.optim.AdamW(generator.parameters(), lr=args.generator_learning_rate)
    d_optimizer = torch.optim.AdamW(discriminator.parameters(), lr=args.discriminator_learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    metrics = []
    total_epochs = args.pretrain_epochs + args.epochs
    for epoch in range(1, total_epochs + 1):
        pretrain = epoch <= args.pretrain_epochs
        count = 0
        g_total = d_total = 0.0
        for sample_id, clean, noisy, spans in encoded_prompts(
                samples, backend, args.dp_eta, args.max_input_tokens, args.max_chunk_tokens):
            clean_tokens = [clean[:, start:end, :].float() for start, end in spans]
            noisy_tokens = [noisy[:, start:end, :].float() for start, end in spans]
            g_optimizer.zero_grad(set_to_none=True)
            generated = [generator(tokens) for tokens in noisy_tokens]
            real_flat = torch.cat([real.reshape(-1, width) for real in clean_tokens])
            fake_flat = torch.cat([fake.reshape(-1, width) for fake in generated])
            reconstruction = F.mse_loss(fake_flat, real_flat)
            if pretrain:
                g_loss = reconstruction
            else:
                for parameter in discriminator.parameters():
                    parameter.requires_grad_(False)
                fake_logits = discriminator(fake_flat)
                adversarial = F.binary_cross_entropy_with_logits(
                    fake_logits, torch.ones_like(fake_logits))
                g_loss = reconstruction + args.adversarial_weight * adversarial
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            g_optimizer.step()
            if not pretrain:
                for parameter in discriminator.parameters():
                    parameter.requires_grad_(True)
                d_optimizer.zero_grad(set_to_none=True)
                real_logits = discriminator(real_flat.detach())
                fake_logits = discriminator(fake_flat.detach())
                d_loss = 0.5 * (
                    F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits)) +
                    F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits)))
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
                d_optimizer.step()
                d_total += float(d_loss.detach())
            count += 1
            g_total += float(g_loss.detach())
            if count % args.log_every == 0:
                print(json.dumps({"epoch": epoch, "phase": "pretrain" if pretrain else "gan",
                                  "prompts": count, "generator_loss": g_total / count,
                                  "sample_id": sample_id}), flush=True)
        if count == 0:
            raise ValueError("no training prompts fit within the input limit")
        checkpoint = output / f"checkpoint-epoch-{epoch:02d}"
        config = checkpoint_config(args, "gan_dp", generator.architecture(), epoch, count)
        config.update({"phase": "pretrain" if pretrain else "gan",
                       "discriminator_checkpoint": "discriminator.safetensors",
                       "generator_learning_rate": args.generator_learning_rate,
                       "discriminator_learning_rate": args.discriminator_learning_rate,
                       "adversarial_weight": args.adversarial_weight,
                       "objective": "embedding MSE pretraining, then BCE GAN plus embedding MSE"})
        save_module(generator, checkpoint, config)
        save_file({key: value.detach().cpu().contiguous()
                   for key, value in discriminator.state_dict().items()},
                  checkpoint / "discriminator.safetensors")
        metrics.append({"epoch": epoch, "phase": config["phase"], "prompts": count,
                        "generator_loss": g_total / count,
                        "discriminator_loss": d_total / count if not pretrain else None})
        print(json.dumps(metrics[-1]), flush=True)
    with (output / "training_metrics.jsonl").open("w", encoding="utf-8") as stream:
        for row in metrics:
            stream.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--pretrain-epochs", type=int, default=1)
    parser.add_argument("--generator-learning-rate", type=float, default=2e-4)
    parser.add_argument("--discriminator-learning-rate", type=float, default=5e-5)
    parser.add_argument("--adversarial-weight", type=float, default=1.0)
    args = parser.parse_args()
    if min(args.generator_learning_rate, args.discriminator_learning_rate) <= 0:
        parser.error("learning rates must be positive")
    if args.adversarial_weight < 0 or (args.limit_train_samples is not None and args.limit_train_samples < 1):
        parser.error("adversarial weight cannot be negative; sample limit must be positive")
    train(args)


if __name__ == "__main__":
    main()
