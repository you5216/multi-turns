"""Chat prompt encoding with repeatable d-chi noise on selected user messages."""

from __future__ import annotations

import torch

from .dchi import UserMessageDP


class PromptTooLong(ValueError):
    """A prompt exceeds the configured token limit before embedding allocation."""


def encode_messages(tokenizer, model, messages: list[dict],
                    noise_keys: dict[int, str] | None = None,
                    dp: UserMessageDP | None = None,
                    noise_etas: dict[int, float] | None = None,
                    max_embedding_norm: float | None = 0.974,
                    mask_input_ids: bool = False,
                    max_input_tokens: int | None = None,
                    return_protected_context: bool = False):
    if max_embedding_norm is not None and max_embedding_norm <= 0:
        raise ValueError("max_embedding_norm must be positive or None")
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True,
                        return_tensors="pt")
    token_count = encoded["input_ids"].shape[-1]
    if max_input_tokens is not None and token_count > max_input_tokens:
        raise PromptTooLong(f"prompt has {token_count} tokens; limit is {max_input_tokens}")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    input_ids = encoded["input_ids"].to(model.get_input_embeddings().weight.device)
    embedding_layer = model.get_input_embeddings()
    with torch.no_grad():
        clean_embeddings = embedding_layer(input_ids)
    noisy_embeddings = clean_embeddings.clone()
    protected_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    protected_positions = []

    if noise_keys:
        if dp is None:
            raise ValueError("a DP mechanism is required when noise keys are provided")
        cursor = 0
        for message_index, message in enumerate(messages):
            content = message["content"]
            start = rendered.find(content, cursor)
            if start < 0:
                raise ValueError(f"could not locate message {message_index} in rendered prompt")
            end = start + len(content)
            cursor = end
            key = noise_keys.get(message_index)
            if key is None:
                continue
            eta = noise_etas.get(message_index, dp.eta) if noise_etas else dp.eta
            if eta <= 0:
                raise ValueError("per-message DP eta must be positive")
            positions = [index for index, (left, right) in enumerate(offsets)
                         if left < end and right > start]
            if not positions:
                raise ValueError(f"message {message_index} has no token positions for DP")
            indices = torch.tensor(positions, device=noisy_embeddings.device)
            protected_positions.extend(positions)
            protected_mask[0, indices] = True
            noise = UserMessageDP(eta).noise(
                (len(positions), noisy_embeddings.shape[-1]),
                device=noisy_embeddings.device, dtype=noisy_embeddings.dtype, key=key,
            )
            noisy_embeddings[0, indices] += noise
            if max_embedding_norm is not None:
                selected = noisy_embeddings[0, indices]
                norms = selected.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
                noisy_embeddings[0, indices] = selected * (
                    max_embedding_norm / norms
                ).clamp(max=1.0)

    model_inputs = {name: value.to(input_ids.device) for name, value in encoded.items()}
    if mask_input_ids and protected_mask.any():
        placeholder = tokenizer.eos_token_id
        if placeholder is None:
            raise ValueError("tokenizer needs an EOS token to mask protected input IDs")
        input_ids = input_ids.masked_fill(protected_mask, placeholder)
    model_inputs["input_ids"] = input_ids
    if return_protected_context:
        if not protected_positions:
            raise ValueError("SnD needs at least one DP-protected user token")
        indices = torch.tensor(protected_positions, device=clean_embeddings.device)
        client_clean = clean_embeddings[:, indices, :].float().mean(dim=1)
        client_noise = (noisy_embeddings[:, indices, :].float()
                        - clean_embeddings[:, indices, :].float()).mean(dim=1)
        return model_inputs, clean_embeddings, noisy_embeddings, client_clean, client_noise
    return model_inputs, clean_embeddings, noisy_embeddings
