"""Client-side, output-representation denoiser inspired by SnD."""

from __future__ import annotations

import torch
from torch import nn

class SnDDenoiser(nn.Module):
    """Correct one server output state using client-held input and noise summaries."""

    def __init__(self, embedding_size: int, hidden_size: int = 256,
                 num_layers: int = 2, num_heads: int = 8):
        super().__init__()
        if min(embedding_size, hidden_size, num_layers, num_heads) < 1:
            raise ValueError("all architecture dimensions must be positive")
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        blocks = []
        width = 3 * embedding_size
        for _ in range(num_layers):
            blocks.extend((nn.Linear(width, hidden_size), nn.GELU(),
                           nn.LayerNorm(hidden_size)))
            width = hidden_size
        self.denoise = nn.Sequential(*blocks, nn.Linear(width, embedding_size))
        nn.init.zeros_(self.denoise[-1].weight)
        nn.init.zeros_(self.denoise[-1].bias)

    def forward(self, output_state: torch.Tensor, clean_input: torch.Tensor,
                noise: torch.Tensor) -> torch.Tensor:
        if output_state.ndim != 2 or clean_input.ndim != 2 or noise.ndim != 2:
            raise ValueError("SnD expects [batch, hidden] output and client-context vectors")
        if clean_input.shape != noise.shape or output_state.shape[0] != clean_input.shape[0]:
            raise ValueError("SnD output and client-context batch dimensions must match")
        features = torch.cat((output_state.float(), clean_input.float(), noise.float()), dim=-1)
        return output_state.float() + self.denoise(features)

    def architecture(self) -> dict:
        return {"embedding_size": self.embedding_size, "hidden_size": self.hidden_size,
                "num_layers": self.num_layers, "num_heads": self.num_heads}
