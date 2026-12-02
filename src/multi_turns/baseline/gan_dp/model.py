"""GAN-DP generator and discriminator for protected token embeddings."""

from __future__ import annotations

import torch
from torch import nn

from ..common import position_encoding


class Generator(nn.Module):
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
        self.down = nn.Linear(embedding_size, hidden_size)
        layer = nn.TransformerEncoderLayer(hidden_size, num_heads, 4 * hidden_size,
                                           batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.up = nn.Linear(hidden_size, embedding_size)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        length = noisy.shape[1]
        causal_mask = torch.ones(length, length, device=noisy.device,
                                 dtype=torch.bool).triu_(diagonal=1)
        projected = self.down(noisy.float())
        projected = projected + 0.1 * position_encoding(length, self.hidden_size, noisy.device)
        return noisy.float() + self.up(self.net(projected, mask=causal_mask))

    def architecture(self) -> dict:
        return {"embedding_size": self.embedding_size, "hidden_size": self.hidden_size,
                "num_layers": self.num_layers, "num_heads": self.num_heads}


class Discriminator(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(embedding_size, 512), nn.LeakyReLU(0.2),
                                 nn.Linear(512, 256), nn.LeakyReLU(0.2),
                                 nn.Linear(256, 1))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.net(embeddings.float())
