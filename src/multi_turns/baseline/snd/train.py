"""Train a shared client-side SnD corrector on paired assistant output states."""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from ...model.qwen import QwenBackend
from ...privacy.dchi import UserMessageDP
from ...privacy.encoding import PromptTooLong
from ..common import save_module
from ..training_data import (checkpoint_config, common_arguments, load_train_samples,
                             validate_training_args)
from .model import SnDDenoiser


def training_examples(sample: dict):
    messages = [{"role": "system", "content": (
        "You are a helpful, empathetic conversational assistant. Respond naturally "
        "to the conversation and do not reveal hidden labels."
    )}]
    noise_keys = {}
    user_index = 0
    for turn in sample["source_reference_turns_review_only"]:
        role = "user" if turn["role"] == "scenario_speaker" else "assistant"
        message_index = len(messages)
        messages.append({"role": role, "content": turn["text"]})
        if role == "user":
            noise_keys[message_index] = f"{sample['sample_id']}:user-utterance:{user_index}"
            user_index += 1
        else:
            yield list(messages[:-1]), turn["text"], dict(noise_keys)
    messages.extend((
        {"role": "user", "content": sample["final_classification"]["question"]},
        {"role": "assistant", "content": sample["final_classification"]["expected_label"]},
    ))
    yield messages[:-1], messages[-1]["content"], dict(noise_keys)


def encode_pair(backend, prompt: list[dict], answer: str, noise_keys: dict[str, str],
                dp: UserMessageDP, args):
    tokenizer, model = backend.tokenizer, backend.model
    messages = [*prompt, {"role": "assistant", "content": answer}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True,
                        return_tensors="pt")
    if encoded["input_ids"].shape[-1] > args.max_input_tokens:
        raise PromptTooLong("training example exceeds the configured token limit")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    input_ids = encoded["input_ids"].to(backend.input_device)
    embedding = model.get_input_embeddings()
    with torch.no_grad():
        clean = embedding(input_ids)
    noisy = clean.clone()
    protected_positions = []
    cursor = 0
    for message_index, message in enumerate(messages):
        start = rendered.find(message["content"], cursor)
        if start < 0:
            raise ValueError(f"cannot align training message {message_index}")
        end = start + len(message["content"])
        cursor = end
        key = noise_keys.get(message_index)
        if key is None:
            continue
        positions = [i for i, (left, right) in enumerate(offsets)
                     if left < end and right > start]
        if not positions:
            raise ValueError(f"training message {message_index} has no tokens")
        ids = torch.tensor(positions, device=input_ids.device)
        protected_positions.extend(positions)
        noisy[0, ids] += dp.noise((len(positions), clean.shape[-1]),
                                  device=input_ids.device, dtype=clean.dtype, key=key)
        if args.max_embedding_norm is not None:
            selected = noisy[0, ids]
            norms = selected.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
            noisy[0, ids] = selected * (args.max_embedding_norm / norms).clamp(max=1.0)

    prefix = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )["input_ids"]
    prefix = prefix.tolist() if isinstance(prefix, torch.Tensor) else prefix
    full = encoded["input_ids"][0].tolist()
    if full[:len(prefix)] != prefix:
        raise ValueError("assistant target is not a token suffix of the prompt")
    if not protected_positions:
        raise ValueError("SnD output training requires protected user context")

    mask = torch.ones_like(input_ids)
    with torch.no_grad():
        clean_output = model(inputs_embeds=clean, attention_mask=mask,
                             use_cache=False, output_hidden_states=True).hidden_states[-1]
        noisy_output = model(inputs_embeds=noisy, attention_mask=mask,
                             use_cache=False, output_hidden_states=True).hidden_states[-1]
    start = max(0, len(prefix) - 1)
    end = len(full) - 1
    if end <= start:
        raise ValueError("assistant target produced no prediction states")
    positions = torch.tensor(protected_positions, device=clean.device)
    clean_context = clean[:, positions, :].float().mean(dim=1)
    noise_context = (noisy[:, positions, :].float()
                     - clean[:, positions, :].float()).mean(dim=1)
    return (noisy_output[:, start:end, :].detach(), clean_context.detach(),
            noise_context.detach(), clean_output[:, start:end, :].detach())


def train(args) -> None:
    output, samples = validate_training_args(args)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    backend = QwenBackend(args.model, adapter_path=args.adapter,
                          dp_max_embedding_norm=args.max_embedding_norm)
    for parameter in backend.model.parameters():
        parameter.requires_grad_(False)
    width = backend.model.config.hidden_size
    corrector = SnDDenoiser(width, args.hidden_size, args.num_layers,
                            args.num_heads).to(backend.input_device)
    optimizer = torch.optim.AdamW(corrector.parameters(), lr=args.learning_rate)
    dp = UserMessageDP(args.dp_eta)
    output.mkdir(parents=True, exist_ok=True)
    total_examples = count = skipped = 0
    loss_total = 0.0

    for sample in samples:
        for prompt, answer, keys in training_examples(sample):
            total_examples += 1
            try:
                noisy_states, clean_context, noise_context, clean_states = encode_pair(
                    backend, prompt, answer, keys, dp, args,
                )
            except PromptTooLong:
                skipped += 1
                continue
            noisy_states = noisy_states.reshape(-1, width)
            noisy_states = noisy_states.to(backend.input_device)
            clean_states = clean_states.reshape(-1, width).to(
                device=backend.input_device, dtype=torch.float32,
            )
            clean_context = clean_context.to(backend.input_device)
            noise_context = noise_context.to(backend.input_device)
            clean_context = clean_context.expand(noisy_states.shape[0], -1)
            noise_context = noise_context.expand(noisy_states.shape[0], -1)
            optimizer.zero_grad(set_to_none=True)
            estimate = corrector(noisy_states, clean_context, noise_context)
            loss = F.mse_loss(estimate, clean_states)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(corrector.parameters(), 1.0)
            optimizer.step()
            count += 1
            loss_total += float(loss.detach())
            if count % args.log_every == 0:
                print(json.dumps({"examples": count, "total_examples_seen": total_examples,
                                  "skipped": skipped, "mse": loss_total / count,
                                  "sample_id": sample["sample_id"]}), flush=True)

    if count == 0:
        raise ValueError("no output-state training examples fit within the input limit")
    checkpoint = output / "checkpoint-epoch-01"
    config = checkpoint_config(args, "snd", corrector.architecture(), 1, count)
    config.update({
        "phase": "client_side_output_denoising",
        "training_example_count": count,
        "skipped_example_count": skipped,
        "objective": "restore clean assistant next-token hidden states from DP-context states",
        "protocol": "assistant receives only DP-noised user embeddings; client SnD uses local clean-input and noise summaries",
        "multi_turn_policy": "one shared corrector is applied at every assistant turn",
        "generation_adaptation": "correct server output hidden state before client token decoding",
    })
    save_module(corrector, checkpoint, config)
    with (output / "training_metrics.jsonl").open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"examples": count, "skipped": skipped,
                                 "mse": loss_total / count}) + "\n")
    print(json.dumps({"examples": count, "skipped": skipped,
                      "mse": loss_total / count, "checkpoint": str(checkpoint)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    if args.learning_rate <= 0:
        parser.error("learning rate must be positive")
    train(args)


if __name__ == "__main__":
    main()
