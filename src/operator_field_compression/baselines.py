from __future__ import annotations

import math

import torch


def grouped_symmetric_quantize(weight: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, int]:
    flat = weight.flatten()
    padded_count = math.ceil(flat.numel() / group_size) * group_size
    padded = torch.zeros(padded_count, dtype=flat.dtype)
    padded[: flat.numel()] = flat
    groups = padded.view(-1, group_size)
    levels = 2 ** (bits - 1) - 1
    scales = groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / levels
    quantized = (groups / scales).round().clamp(-levels, levels) * scales
    # Payload, fp16 scales, plus two uint32 shape values per tensor.
    storage_bits = flat.numel() * bits + len(scales) * 16 + 64
    return quantized.flatten()[: flat.numel()].view_as(weight), storage_bits


def quantize_collection(weights: dict[str, torch.Tensor], bits: int, group_size: int) -> tuple[dict[str, torch.Tensor], int]:
    output, total_bits = {}, 0
    for name, weight in weights.items():
        output[name], used = grouped_symmetric_quantize(weight, bits, group_size)
        total_bits += used
    return output, total_bits


def truncated_svd(weight: torch.Tensor, rank_fraction: float) -> tuple[torch.Tensor, int]:
    rank = max(1, round(min(weight.shape) * rank_fraction))
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    reconstructed = (u[:, :rank] * s[:rank]) @ vh[:rank]
    storage_bits = (weight.shape[0] * rank + rank + rank * weight.shape[1]) * 16 + 96
    return reconstructed, storage_bits


def svd_collection(weights: dict[str, torch.Tensor], rank_fraction: float) -> tuple[dict[str, torch.Tensor], int]:
    output, total_bits = {}, 0
    for name, weight in weights.items():
        output[name], used = truncated_svd(weight, rank_fraction)
        total_bits += used
    return output, total_bits

