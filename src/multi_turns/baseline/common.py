"""Shared token-span handling and checkpoint rules for embedding baselines."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


PROJECT = Path(__file__).resolve().parents[3]
CHECKPOINT_ROOT = PROJECT / "src/multi_turns/model/checkpoint"


def position_encoding(length: int, width: int, device: torch.device) -> torch.Tensor:
    """Fixed positions for the compact decoder-style baseline blocks."""
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    scales = torch.exp(torch.arange(0, width, 2, device=device, dtype=torch.float32)
                       * (-math.log(10000.0) / width))
    angles = positions * scales
    encoded = torch.zeros(length, width, device=device, dtype=torch.float32)
    encoded[:, 0::2] = torch.sin(angles)
    encoded[:, 1::2] = torch.cos(angles[:, :encoded[:, 1::2].shape[1]])
    return encoded.unsqueeze(0)


def checked_output(path: Path) -> Path:
    path = path.resolve()
    try:
        path.relative_to(CHECKPOINT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"checkpoint must be inside {CHECKPOINT_ROOT}") from exc
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"checkpoint directory is not empty: {path}")
    return path


def protected_spans(clean: torch.Tensor, noisy: torch.Tensor,
                    max_chunk_tokens: int) -> list[tuple[int, int]]:
    """Find contiguous DP-affected tokens; leave every other prompt token alone."""
    if clean.shape != noisy.shape or clean.ndim != 3 or clean.shape[0] != 1:
        raise ValueError("expected matching [1, tokens, hidden] embeddings")
    if max_chunk_tokens < 1:
        raise ValueError("max_chunk_tokens must be positive")
    positions = torch.where(torch.any(clean[0] != noisy[0], dim=-1))[0].tolist()
    if not positions:
        return []
    spans = []
    start = previous = positions[0]
    for position in positions[1:]:
        if position != previous + 1 or position - start >= max_chunk_tokens:
            spans.append((start, previous + 1))
            start = position
        previous = position
    spans.append((start, previous + 1))
    return spans


def correct_embeddings(module, clean: torch.Tensor, noisy: torch.Tensor,
                       max_chunk_tokens: int, *, method: str) -> torch.Tensor:
    """Apply a fitted corrector to protected user spans only."""
    corrected = noisy.clone()
    for start, end in protected_spans(clean, noisy, max_chunk_tokens):
        observed = noisy[:, start:end, :].float()
        if method == "snd":
            raise ValueError("SnD is output-side; it cannot correct user inputs before generation")
        elif method == "gan_dp":
            estimate = module(observed)
        else:
            raise ValueError(f"unknown embedding baseline: {method}")
        corrected[:, start:end, :] = estimate.to(corrected.dtype)
    return corrected


def save_module(module: torch.nn.Module, path: Path, config: dict) -> None:
    path.mkdir(parents=True, exist_ok=False)
    save_file({key: value.detach().cpu().contiguous()
               for key, value in module.state_dict().items()}, path / "model.safetensors")
    with (path / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def load_module(path: Path, expected_method: str, constructor):
    with (path / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("method") != expected_method:
        raise ValueError(f"expected {expected_method} checkpoint at {path}")
    module = constructor(**config["architecture"])
    module.load_state_dict(load_file(path / "model.safetensors", device="cpu"))
    return module.eval(), config
