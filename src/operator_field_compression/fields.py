from __future__ import annotations

import copy
import math

import torch
from torch import nn

from .targets import TensorSpec, module_lookup


def coordinate_features(row: torch.Tensor, col: torch.Tensor, bands: int) -> torch.Tensor:
    coords = torch.stack([row, col], dim=-1)
    if bands == 0:
        return coords
    frequencies = (2.0 ** torch.arange(bands, device=coords.device, dtype=coords.dtype)) * math.pi
    angles = coords.unsqueeze(-1) * frequencies
    return torch.cat([coords, torch.sin(angles).flatten(1), torch.cos(angles).flatten(1)], dim=-1)


def make_mlp(in_dim: int, hidden_dim: int, depth: int, out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = in_dim
    for _ in range(depth - 1):
        layers.extend([nn.Linear(current, hidden_dim), nn.SiLU()])
        current = hidden_dim
    layers.append(nn.Linear(current, out_dim))
    return nn.Sequential(*layers)


class SharedBlockField(nn.Module):
    """G1: one generator, independent tensor latents, and module embeddings."""

    def __init__(self, specs: list[TensorSpec], block_size: int, latent_dim: int, module_dim: int,
                 hidden_dim: int, depth: int, fourier_bands: int):
        super().__init__()
        module_names, tensor_to_module = module_lookup(specs)
        self.specs = specs
        self.block_size = block_size
        self.fourier_bands = fourier_bands
        self.module_names = module_names
        self.register_buffer("tensor_to_module", tensor_to_module)
        self.tensor_latents = nn.Embedding(len(specs), latent_dim)
        self.module_embeddings = nn.Embedding(len(module_names), module_dim)
        coord_dim = 2 + fourier_bands * 4
        self.generator = make_mlp(coord_dim + latent_dim + module_dim, hidden_dim, depth, block_size**2)

    def forward(self, tensor_ids: torch.Tensor, row_ids: torch.Tensor, col_ids: torch.Tensor) -> torch.Tensor:
        row_den = torch.tensor([max(self.specs[i].row_blocks - 1, 1) for i in tensor_ids.tolist()], device=tensor_ids.device)
        col_den = torch.tensor([max(self.specs[i].col_blocks - 1, 1) for i in tensor_ids.tolist()], device=tensor_ids.device)
        row = row_ids.float() / row_den.float() * 2 - 1
        col = col_ids.float() / col_den.float() * 2 - 1
        coord = coordinate_features(row, col, self.fourier_bands)
        latent = self.tensor_latents(tensor_ids)
        module = self.module_embeddings(self.tensor_to_module[tensor_ids])
        return self.generator(torch.cat([coord, latent, module], dim=-1))


class IndependentBlockField(nn.Module):
    """G0: a separate coordinate generator for every target tensor."""

    def __init__(self, specs: list[TensorSpec], block_size: int, hidden_dim: int, depth: int, fourier_bands: int):
        super().__init__()
        self.specs = specs
        self.block_size = block_size
        self.fourier_bands = fourier_bands
        coord_dim = 2 + fourier_bands * 4
        self.generators = nn.ModuleList(
            [make_mlp(coord_dim, hidden_dim, depth, block_size**2) for _ in specs]
        )

    def forward(self, tensor_ids: torch.Tensor, row_ids: torch.Tensor, col_ids: torch.Tensor) -> torch.Tensor:
        output = torch.empty(len(tensor_ids), self.block_size**2, device=tensor_ids.device)
        for tensor_id in tensor_ids.unique().tolist():
            selected = tensor_ids == tensor_id
            spec = self.specs[tensor_id]
            row = row_ids[selected].float() / max(spec.row_blocks - 1, 1) * 2 - 1
            col = col_ids[selected].float() / max(spec.col_blocks - 1, 1) * 2 - 1
            prediction = self.generators[tensor_id](coordinate_features(row, col, self.fourier_bands))
            output[selected] = prediction.to(output.dtype)
        return output


def fake_quantized_copy(model: nn.Module, bits: int) -> nn.Module:
    clone = copy.deepcopy(model)
    if bits >= 16:
        return clone
    levels = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for parameter in clone.parameters():
            scale = parameter.abs().amax().clamp_min(1e-12) / levels
            parameter.copy_((parameter / scale).round().clamp(-levels, levels) * scale)
    return clone
