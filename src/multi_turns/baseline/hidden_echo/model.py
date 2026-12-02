"""Qwen3-compatible, layer-wise HiddenEcho-style hidden-state correction."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn


class EchoLayer(nn.Module):
    """A bottleneck side block that combines clean embeddings and noisy states."""

    def __init__(self, hidden_size: int, bottleneck_size: int):
        super().__init__()
        self.clean_down = nn.Linear(hidden_size, bottleneck_size, bias=False)
        self.hidden_down = nn.Linear(hidden_size, bottleneck_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(bottleneck_size))
        self.norm = nn.LayerNorm(bottleneck_size)
        self.transform = nn.Sequential(
            nn.Linear(bottleneck_size, bottleneck_size * 2),
            nn.GELU(),
            nn.Linear(bottleneck_size * 2, bottleneck_size),
        )
        self.up = nn.Linear(bottleneck_size, hidden_size, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, clean_embedding: torch.Tensor, hidden: torch.Tensor,
                previous: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        clean = self.clean_down(clean_embedding.float())
        noisy = self.hidden_down(hidden.float())
        prior = clean if previous is None else previous.float()
        gate = torch.sigmoid(self.gate).view(1, 1, -1)
        fused = gate * prior + (1.0 - gate) * noisy
        side = prior + self.transform(self.norm(fused))
        corrected = hidden.float() + self.up(side - noisy)
        return corrected.to(hidden.dtype), side


class HiddenEcho(nn.Module):
    """One shared multi-turn corrector with depth-specific side blocks."""

    def __init__(self, hidden_size: int, num_hidden_layers: int,
                 reduction_factor: int = 8):
        super().__init__()
        if hidden_size < 1 or num_hidden_layers < 1 or reduction_factor < 1:
            raise ValueError("hidden size, layer count, and reduction factor must be positive")
        bottleneck = max(16, hidden_size // reduction_factor)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.reduction_factor = reduction_factor
        self.layers = nn.ModuleList(
            EchoLayer(hidden_size, bottleneck) for _ in range(num_hidden_layers)
        )

    @classmethod
    def from_config(cls, path: Path) -> "HiddenEcho":
        with (path / "hidden_echo_config.json").open(encoding="utf-8") as stream:
            config = json.load(stream)
        module = cls(**config)
        state_path = path / "hidden_echo.safetensors"
        if state_path.is_file():
            from safetensors.torch import load_file
            state = load_file(state_path, device="cpu")
        else:
            state = torch.load(path / "hidden_echo.pt", map_location="cpu", weights_only=True)
        module.load_state_dict(state)
        return module

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file

        save_file({key: value.detach().cpu().contiguous()
                   for key, value in self.state_dict().items()},
                  path / "hidden_echo.safetensors")
        with (path / "hidden_echo_config.json").open("w", encoding="utf-8") as stream:
            json.dump({"hidden_size": self.hidden_size,
                       "num_hidden_layers": self.num_hidden_layers,
                       "reduction_factor": self.reduction_factor}, stream, indent=2)
            stream.write("\n")

    def install(self, model: nn.Module, clean_embeddings: torch.Tensor) -> "HiddenEchoSession":
        return HiddenEchoSession(self, model, clean_embeddings)


def find_qwen3_layers(model: nn.Module) -> tuple[nn.Module, nn.ModuleList]:
    """Find the Qwen3 decoder and token embedding modules through PEFT wrappers."""
    decoder = None
    for module in model.modules():
        if (module.__class__.__name__ == "Qwen3Model"
                and isinstance(getattr(module, "layers", None), nn.ModuleList)):
            decoder = module
            break
    if decoder is None:
        raise ValueError("model does not contain a Qwen3Model decoder")
    layers = decoder.layers
    if not layers or any(layer.__class__.__name__ != "Qwen3DecoderLayer" for layer in layers):
        raise ValueError("unexpected Qwen3 decoder layer layout")
    return model.get_input_embeddings(), layers


class HiddenEchoSession:
    """Temporarily correct each decoder layer during a forward/generation call."""

    def __init__(self, corrector: HiddenEcho, model: nn.Module,
                 clean_embeddings: torch.Tensor):
        self.corrector = corrector
        self.embedding, self.decoder_layers = find_qwen3_layers(model)
        if len(self.decoder_layers) != corrector.num_hidden_layers:
            raise ValueError("HiddenEcho layer count does not match Qwen3")
        if clean_embeddings.shape[-1] != corrector.hidden_size:
            raise ValueError("clean embedding width does not match HiddenEcho")
        self.clean_embeddings = clean_embeddings.detach()
        self.side_states: list[torch.Tensor | None] = [None] * len(self.decoder_layers)
        self.corrected_states: list[torch.Tensor | None] = [None] * len(self.decoder_layers)
        self.handles = []
        self.prompt_correction_sum = 0.0
        self.prompt_correction_count = 0
        self.reply_correction_sum = 0.0
        self.reply_correction_count = 0

    @property
    def prompt_correction_magnitude(self) -> float:
        return self.prompt_correction_sum / self.prompt_correction_count if self.prompt_correction_count else 0.0

    @property
    def reply_correction_magnitude(self) -> float | None:
        return (self.reply_correction_sum / self.reply_correction_count
                if self.reply_correction_count else None)

    def __enter__(self):
        def capture_generated_embedding(_module, _inputs, output):
            if output.shape[1] <= 1:
                self.clean_embeddings = output.detach()

        self.handles.append(self.embedding.register_forward_hook(capture_generated_embedding))
        for layer_index, layer in enumerate(self.decoder_layers):
            device = next(layer.parameters()).device
            block = self.corrector.layers[layer_index].to(device=device)

            def correct(_module, _inputs, output, *, index=layer_index, echo_block=block):
                hidden = output[0] if isinstance(output, tuple) else output
                if index == 0:
                    self.side_states = [None] * len(self.decoder_layers)
                clean = self.clean_embeddings
                if clean.shape[1] != hidden.shape[1]:
                    clean = clean[:, -hidden.shape[1]:, :]
                clean = clean.to(device=hidden.device, dtype=torch.float32)
                previous = self.side_states[index - 1] if index else None
                if previous is not None:
                    previous = previous.to(device=hidden.device)
                corrected, side = echo_block(clean, hidden, previous)
                with torch.no_grad():
                    change = (corrected.float() - hidden.float()).norm(dim=-1)
                    scale = hidden.float().norm(dim=-1).clamp_min(1e-6)
                    magnitude = float((change / scale).mean().item())
                    if hidden.shape[1] > 1:
                        self.prompt_correction_sum += magnitude
                        self.prompt_correction_count += 1
                    else:
                        self.reply_correction_sum += magnitude
                        self.reply_correction_count += 1
                self.side_states[index] = side
                self.corrected_states[index] = corrected
                return (corrected, *output[1:]) if isinstance(output, tuple) else corrected

            self.handles.append(layer.register_forward_hook(correct))
        return self

    def __exit__(self, exc_type, exc, traceback):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False
