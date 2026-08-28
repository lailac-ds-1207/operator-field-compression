from __future__ import annotations

import math
import random
from collections.abc import Callable

import torch
from torch import nn
from tqdm import tqdm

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

    if config.epochs is not None:
        if config.sampling != "epoch":
            raise ValueError("train.epochs requires train.sampling: epoch")
        total_steps = config.epochs * math.ceil(len(store) / config.batch_size)

        def batch_ids():
            for _ in range(config.epochs):
                permutation = torch.randperm(len(store))
                for start in range(0, len(store), config.batch_size):
                    yield permutation[start : start + config.batch_size]
    else:
        total_steps = config.steps

        def batch_ids():
            for _ in range(config.steps):
                yield torch.tensor(random.choices(range(len(store)), k=config.batch_size))

    progress = tqdm(batch_ids(), total=total_steps, desc=field.__class__.__name__)
    for step, ids in enumerate(progress):
        batch = {key: value.to(device, non_blocking=True) for key, value in store.get(ids).items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            prediction = field(batch["tensor_ids"], batch["row_ids"], batch["col_ids"])
            squared = ((prediction - batch["values"]) ** 2) * batch["masks"]
            signal = batch["values"].square() * batch["masks"]
            if config.loss == "block_relative":
                loss = (squared.sum(dim=1) / signal.sum(dim=1).clamp_min(1e-8)).mean()
            elif config.loss == "global_relative":
                loss = squared.sum() / signal.sum().clamp_min(1e-8)
            elif config.loss == "mse":
                loss = squared.sum() / batch["masks"].sum().clamp_min(1)
            else:
                raise ValueError(f"Unknown train.loss: {config.loss}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        history.append(float(loss.detach()))
        if (step + 1) % config.log_every == 0:
            mean_loss = sum(history[-config.log_every:]) / config.log_every
            progress.set_postfix(loss=f"{mean_loss:.4g}")
            logger(f"step={step + 1}/{total_steps} {config.loss}={mean_loss:.6g}")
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
