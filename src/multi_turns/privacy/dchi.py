"""Deterministic per-utterance d-chi embedding perturbation."""

from __future__ import annotations

import hashlib


def stable_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") % (2**63 - 1)


def sample_dchi_noise(shape: tuple[int, ...], eta: float, *, device, dtype, seed: int):
    import torch

    if eta <= 0:
        raise ValueError("eta must be positive")
    dimension = shape[-1]
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    concentration = torch.full((shape[0], dimension), float(dimension),
                                device=device, dtype=torch.float32)
    gamma = torch._standard_gamma(concentration, generator=generator) / eta
    uniform = 2 * torch.rand(shape, device=device, dtype=torch.float32, generator=generator) - 1
    return (gamma * uniform).to(dtype=dtype)


class UserMessageDP:
    def __init__(self, eta: float):
        if eta <= 0:
            raise ValueError("eta must be positive")
        self.eta = float(eta)

    def noise(self, shape: tuple[int, ...], *, device, dtype, key: str):
        return sample_dchi_noise(shape, self.eta, device=device, dtype=dtype,
                                 seed=stable_seed(key))
