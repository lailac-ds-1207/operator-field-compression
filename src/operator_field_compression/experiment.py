from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .baselines import quantize_collection, svd_collection
from .config import ExperimentConfig
from .data import load_sequences
from .fields import IndependentBlockField, SharedBlockField, fake_quantized_copy
from .metrics import activation_distortion, parameter_bits, perplexity, replaced_weights, weight_metrics
from .targets import BlockStore, select_linear_weights
from .training import fit_field, reconstruct


def _dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def run_experiment(config: ExperimentConfig) -> dict:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.resolved.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    device = torch.device(config.model.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(config.model.name)
    model = AutoModelForCausalLM.from_pretrained(
        config.model.name,
        torch_dtype=_dtype(config.model.dtype),
        low_cpu_mem_usage=True,
    ).to(device).eval()
    model.config.use_cache = False
    specs, weights = select_linear_weights(model, config.model.target_patterns, config.field.block_size)
    store = BlockStore(specs, weights, config.field.block_size)
    sequences = load_sequences(config.data, tokenizer)
    if not sequences:
        raise ValueError("The evaluation corpus did not produce a complete sequence.")
    original_parameter_count = sum(weight.numel() for weight in weights.values())
    metadata = json.dumps([spec.to_dict() for spec in specs], sort_keys=True).encode("utf-8")
    original_ppl = perplexity(model, sequences, device)
    result = {
        "model": config.model.name,
        "device": str(device),
        "target_tensors": len(specs),
        "target_parameters": original_parameter_count,
        "original_ppl": original_ppl,
        "candidates": [],
    }

    def evaluate(name: str, candidate: dict[str, torch.Tensor], storage_bits: int, fit_seconds: float = 0.0):
        metrics = weight_metrics(weights, candidate)
        metrics["activation_distortion"] = activation_distortion(
            model, candidate, sequences[: min(4, len(sequences))], device
        )
        with replaced_weights(model, candidate):
            ppl = perplexity(model, sequences, device)
        result["candidates"].append({
            "name": name,
            "storage_bits": storage_bits,
            "bits_per_original_parameter": storage_bits / original_parameter_count,
            "ppl": ppl,
            "delta_ppl": ppl - original_ppl,
            "fit_seconds": fit_seconds,
            **metrics,
        })
        (output_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    for bits in config.evaluation.baseline_bits:
        candidate, storage = quantize_collection(weights, bits, config.evaluation.quant_group_size)
        evaluate(f"group_quant_{bits}bit", candidate, storage + len(metadata) * 8)
    for fraction in config.evaluation.svd_rank_fractions:
        candidate, storage = svd_collection(weights, fraction)
        evaluate(f"svd_rank_{fraction:g}", candidate, storage + len(metadata) * 8)

    field_args = dict(
        specs=specs,
        block_size=config.field.block_size,
        hidden_dim=config.field.hidden_dim,
        depth=config.field.depth,
        fourier_bands=config.field.fourier_bands,
    )
    fields = {
        "g0": IndependentBlockField(**field_args),
        "g1": SharedBlockField(
            **field_args,
            latent_dim=config.field.latent_dim,
            module_dim=config.field.module_dim,
        ),
    }
    for name, field in fields.items():
        start = time.perf_counter()
        history = fit_field(field, store, config.train, device)
        fit_seconds = time.perf_counter() - start
        torch.save(
            {"state_dict": field.cpu().state_dict(), "specs": [s.to_dict() for s in specs], "history": history},
            output_dir / f"{name}.pt",
        )
        for bits in config.evaluation.representation_bits:
            quantized_field = fake_quantized_copy(field, bits)
            candidate = reconstruct(quantized_field, store, device)
            storage = parameter_bits(quantized_field, bits, len(metadata))
            evaluate(f"{name}_field_{bits}bit", candidate, storage, fit_seconds)
        field.cpu()
        torch.cuda.empty_cache()
    return result
