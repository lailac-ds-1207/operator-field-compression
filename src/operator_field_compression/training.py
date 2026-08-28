from __future__ import annotations

import random
from collections.abc import Callable

import torch
from torch import nn
from tqdm import trange

from .config import TrainConfig
from .targets import BlockStore, TensorSpec


def fit_field(
    field: nn.Module,
    store: BlockStore,
    config: TrainConfig,
    device: torch.device,
    logger: Callable[[str], None] = print,
) -> list[float]:
    field.to(device).train()
    optimizer = torch.optim.AdamW(field.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    history: list[float] = []
    for step in trange(config.steps, desc=field.__class__.__name__):
        ids = torch.tensor(random.choices(range(len(store)), k=config.batch_size))
        batch = {key: value.to(device, non_blocking=True) for key, value in store.get(ids).items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            prediction = field(batch["tensor_ids"], batch["row_ids"], batch["col_ids"])
            squared = ((prediction - batch["values"]) ** 2) * batch["masks"]
            denominator = (batch["values"].square() * batch["masks"]).sum(dim=1).clamp_min(1e-8)
            loss = (squared.sum(dim=1) / denominator).mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        history.append(float(loss.detach()))
        if (step + 1) % config.log_every == 0:
            logger(f"step={step + 1} relative_block_mse={sum(history[-config.log_every:]) / config.log_every:.6g}")
    return history


@torch.inference_mode()
def reconstruct(field: nn.Module, store: BlockStore, device: torch.device, batch_size: int = 256) -> dict[str, torch.Tensor]:
    field.to(device).eval()
    reconstructed = {spec.name: torch.zeros(spec.rows, spec.cols) for spec in store.specs}
    side = store.block_size
    for batch in store.batches(batch_size):
        tensor_ids = batch["tensor_ids"].to(device)
        values = field(tensor_ids, batch["row_ids"].to(device), batch["col_ids"].to(device)).float().cpu()
        for i, tensor_id in enumerate(batch["tensor_ids"].tolist()):
            spec = store.specs[tensor_id]
            row, col = int(batch["row_ids"][i]), int(batch["col_ids"][i])
            r0, c0 = row * side, col * side
            block = values[i].view(side, side)[: min(side, spec.rows - r0), : min(side, spec.cols - c0)]
            reconstructed[spec.name][r0 : r0 + block.shape[0], c0 : c0 + block.shape[1]] = block
    return reconstructed
