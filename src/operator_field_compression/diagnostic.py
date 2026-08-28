from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ExperimentConfig
from .data import load_sequences
from .fields import DirectBlockLookupField, IndependentBlockField, IndependentBlockLatentField
from .metrics import activation_distortion, parameter_bits, perplexity, replaced_weights, weight_metrics
from .targets import BlockStore, select_linear_weights
from .training import fit_field, reconstruct


def _dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def run_g0_diagnostic(config: ExperimentConfig) -> dict:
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
    original_parameter_count = sum(weight.numel() for weight in weights.values())
    metadata = json.dumps([spec.to_dict() for spec in specs], sort_keys=True).encode("utf-8")

    sequences: list[torch.Tensor] = []
    original_ppl = None
    if config.diagnostic.functional_eval:
        sequences = load_sequences(config.data, tokenizer)
        if not sequences:
            raise ValueError("The evaluation corpus did not produce a complete sequence.")
        original_ppl = perplexity(model, sequences, device)

    result = {
        "kind": "g0_representability_diagnostic",
        "model": config.model.name,
        "device": str(device),
        "target_tensors": len(specs),
        "target_parameters": original_parameter_count,
        "target_blocks": len(store),
        "original_ppl": original_ppl,
        "candidates": [],
    }

    candidates: list[tuple[str, torch.nn.Module]] = []
    common = dict(
        specs=specs,
        block_size=config.field.block_size,
        depth=config.field.depth,
    )
    if config.diagnostic.include_direct_lookup:
        candidates.append(("direct_block_lookup", DirectBlockLookupField(specs, config.field.block_size)))
    for hidden_dim in config.diagnostic.coordinate_hidden_dims:
        candidates.append((
            f"coordinate_h{hidden_dim}",
            IndependentBlockField(
                **common,
                hidden_dim=hidden_dim,
                fourier_bands=config.field.fourier_bands,
            ),
        ))
    for latent_dim in config.diagnostic.block_latent_dims:
        candidates.append((
            f"block_latent_z{latent_dim}",
            IndependentBlockLatentField(
                **common,
                latent_dim=latent_dim,
                hidden_dim=config.diagnostic.block_latent_hidden_dim,
            ),
        ))
    for name, field in candidates:
        parameter_count = sum(parameter.numel() for parameter in field.parameters())
        start = time.perf_counter()
        history = fit_field(field, store, config.train, device)
        fit_seconds = time.perf_counter() - start
        reconstruction = reconstruct(field, store, device)
        metrics = weight_metrics(weights, reconstruction)
        storage_bits = parameter_bits(field, config.diagnostic.representation_bits, len(metadata))
        candidate_result = {
            "name": name,
            "parameters": parameter_count,
            "storage_bits": storage_bits,
            "bits_per_original_parameter": storage_bits / original_parameter_count,
            "fit_seconds": fit_seconds,
            "optimizer_steps": len(history),
            "final_training_loss": sum(history[-min(config.train.log_every, len(history)):]) / max(min(config.train.log_every, len(history)), 1),
            "activation_distortion": None,
            "ppl": None,
            "delta_ppl": None,
            **metrics,
        }
        if (
            config.diagnostic.functional_eval
            and float(metrics["relative_weight_mse"]) <= config.diagnostic.ppl_weight_mse_threshold
        ):
            candidate_result["activation_distortion"] = activation_distortion(
                model,
                reconstruction,
                sequences[: min(config.diagnostic.activation_sequences, len(sequences))],
                device,
            )
            with replaced_weights(model, reconstruction):
                candidate_ppl = perplexity(model, sequences, device)
            candidate_result["ppl"] = candidate_ppl
            candidate_result["delta_ppl"] = candidate_ppl - float(original_ppl)
        result["candidates"].append(candidate_result)
        torch.save(
            {
                "name": name,
                "state_dict": field.cpu().state_dict(),
                "specs": [spec.to_dict() for spec in specs],
                "history": history,
                "metrics": candidate_result,
            },
            output_dir / f"{name}.pt",
        )
        (output_dir / "diagnostic_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        del reconstruction, field
        torch.cuda.empty_cache()
    return result
