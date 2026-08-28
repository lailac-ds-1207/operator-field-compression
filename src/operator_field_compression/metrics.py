from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn


def weight_metrics(reference: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]) -> dict[str, float]:
    error, signal = 0.0, 0.0
    for name, weight in reference.items():
        error += float((weight - candidate[name]).square().sum())
        signal += float(weight.square().sum())
    return {"relative_weight_mse": error / max(signal, 1e-30), "relative_weight_rmse": (error / max(signal, 1e-30)) ** 0.5}


def parameter_bits(module: nn.Module, bits: int, metadata_bytes: int = 0) -> int:
    parameters = list(module.parameters())
    payload = sum(parameter.numel() * bits for parameter in parameters)
    scales = len(parameters) * 16 if bits < 16 else 0
    return payload + scales + metadata_bytes * 8


def model_modules(model: nn.Module, names: set[str]) -> dict[str, nn.Module]:
    return {name: module for name, module in model.named_modules() if name in names}


@contextmanager
def replaced_weights(model: nn.Module, candidate: dict[str, torch.Tensor]) -> Iterator[None]:
    modules = model_modules(model, set(candidate))
    prepared = {
        name: candidate[name].to(device=device, dtype=module.weight.dtype)
        for name, module in modules.items()
    }
    originals: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for name, weight in candidate.items():
                module = modules[name]
                originals[name] = module.weight.detach().cpu().clone()
                module.weight.copy_(weight.to(module.weight.device, dtype=module.weight.dtype))
        yield
    finally:
        with torch.no_grad():
            for name, weight in originals.items():
                modules[name].weight.copy_(weight.to(modules[name].weight.device, dtype=modules[name].weight.dtype))


@torch.inference_mode()
def perplexity(model: nn.Module, sequences: list[torch.Tensor], device: torch.device) -> float:
    total_nll, total_tokens = 0.0, 0
    for input_ids in sequences:
        input_ids = input_ids.to(device)
        logits = model(input_ids=input_ids).logits[:, :-1].float()
        labels = input_ids[:, 1:]
        total_nll += float(F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum"))
        total_tokens += labels.numel()
    return float(torch.exp(torch.tensor(total_nll / max(total_tokens, 1))))


@torch.inference_mode()
def activation_distortion(
    model: nn.Module,
    candidate: dict[str, torch.Tensor],
    sequences: list[torch.Tensor],
    device: torch.device,
) -> float:
    modules = model_modules(model, set(candidate))
    totals = {"error": 0.0, "signal": 0.0}
    handles = []

    def hook(name: str):
        def measure(module: nn.Linear, args: tuple[torch.Tensor, ...], output: torch.Tensor):
            x = args[0]
            estimate = F.linear(x, prepared[name], module.bias)
            totals["error"] += float((output - estimate).float().square().sum())
            totals["signal"] += float(output.float().square().sum())
        return measure

    for name, module in modules.items():
        handles.append(module.register_forward_hook(hook(name)))
    try:
        for input_ids in sequences:
            model(input_ids=input_ids.to(device))
    finally:
        for handle in handles:
            handle.remove()
        prepared.clear()
    return totals["error"] / max(totals["signal"], 1e-30)
