from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Iterator

import torch
from torch import nn


@dataclass(frozen=True)
class TensorSpec:
    name: str
    rows: int
    cols: int
    layer: int
    module: str
    row_blocks: int
    col_blocks: int

    def to_dict(self) -> dict:
        return asdict(self)


def _coordinates(name: str) -> tuple[int, str]:
    layer_match = re.search(r"(?:layers|h|blocks)\.(\d+)", name)
    layer = int(layer_match.group(1)) if layer_match else 0
    parts = name.split(".")
    module = parts[-2] if parts[-1] == "weight" else parts[-1]
    return layer, module


def select_linear_weights(
    model: nn.Module, patterns: list[str], block_size: int
) -> tuple[list[TensorSpec], dict[str, torch.Tensor]]:
    compiled = [re.compile(pattern) for pattern in patterns]
    specs: list[TensorSpec] = []
    weights: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or not any(p.search(name) for p in compiled):
            continue
        weight = module.weight.detach().float().cpu().contiguous()
        rows, cols = weight.shape
        layer, module_name = _coordinates(name)
        specs.append(
            TensorSpec(
                name=name,
                rows=rows,
                cols=cols,
                layer=layer,
                module=module_name,
                row_blocks=math.ceil(rows / block_size),
                col_blocks=math.ceil(cols / block_size),
            )
        )
        weights[name] = weight
    if not specs:
        raise ValueError(f"No nn.Linear modules matched target patterns: {patterns}")
    return specs, weights


class BlockStore:
    """CPU-backed block collection that avoids duplicating full model weights."""

    def __init__(self, specs: list[TensorSpec], weights: dict[str, torch.Tensor], block_size: int):
        self.specs = specs
        self.weights = weights
        self.block_size = block_size
        self.index: list[tuple[int, int, int]] = []
        for tensor_id, spec in enumerate(specs):
            for row in range(spec.row_blocks):
                for col in range(spec.col_blocks):
                    self.index.append((tensor_id, row, col))

    def __len__(self) -> int:
        return len(self.index)

    def get(self, ids: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = len(ids)
        side = self.block_size
        values = torch.zeros(batch, side * side, dtype=torch.float32)
        masks = torch.zeros_like(values)
        tensor_ids, row_ids, col_ids = [], [], []
        for out_i, block_i in enumerate(ids.tolist()):
            tensor_id, row, col = self.index[block_i]
            spec = self.specs[tensor_id]
            r0, c0 = row * side, col * side
            block = self.weights[spec.name][r0 : r0 + side, c0 : c0 + side]
            padded_block = torch.zeros(side, side)
            padded_block[: block.shape[0], : block.shape[1]] = block
            values[out_i] = padded_block.flatten()
            mask = torch.zeros(side, side)
            mask[: block.shape[0], : block.shape[1]] = 1
            masks[out_i] = mask.flatten()
            tensor_ids.append(tensor_id)
            row_ids.append(row)
            col_ids.append(col)
        return {
            "tensor_ids": torch.tensor(tensor_ids, dtype=torch.long),
            "row_ids": torch.tensor(row_ids, dtype=torch.long),
            "col_ids": torch.tensor(col_ids, dtype=torch.long),
            "values": values,
            "masks": masks,
        }

    def batches(self, batch_size: int) -> Iterator[dict[str, torch.Tensor]]:
        for start in range(0, len(self), batch_size):
            yield self.get(torch.arange(start, min(start + batch_size, len(self))))


def module_lookup(specs: list[TensorSpec]) -> tuple[list[str], torch.Tensor]:
    names = sorted({spec.module for spec in specs})
    lookup = {name: idx for idx, name in enumerate(names)}
    return names, torch.tensor([lookup[spec.module] for spec in specs], dtype=torch.long)
