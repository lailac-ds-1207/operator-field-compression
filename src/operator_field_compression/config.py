from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str
    dtype: str = "bfloat16"
    device: str = "cuda"
    target_patterns: list[str] = dataclass_field(default_factory=list)


@dataclass
class DataConfig:
    dataset: str = "wikitext"
    subset: str | None = "wikitext-2-raw-v1"
    split: str = "test"
    text_column: str = "text"
    sequence_length: int = 512
    max_sequences: int = 32
    local_text_file: str | None = None


@dataclass
class FieldConfig:
    block_size: int = 16
    latent_dim: int = 32
    module_dim: int = 16
    hidden_dim: int = 128
    depth: int = 3
    fourier_bands: int = 8


@dataclass
class TrainConfig:
    steps: int = 4000
    epochs: int | None = None
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    log_every: int = 100
    amp: bool = True
    sampling: str = "random"
    loss: str = "block_relative"


@dataclass
class EvaluationConfig:
    representation_bits: list[int] = dataclass_field(default_factory=lambda: [16, 8, 4])
    baseline_bits: list[int] = dataclass_field(default_factory=lambda: [8, 4, 3])
    quant_group_size: int = 128
    svd_rank_fractions: list[float] = dataclass_field(default_factory=lambda: [0.5, 0.25, 0.125])


@dataclass
class DiagnosticConfig:
    coordinate_hidden_dims: list[int] = dataclass_field(default_factory=lambda: [128, 256, 512, 768])
    block_latent_dims: list[int] = dataclass_field(default_factory=lambda: [32, 128])
    block_latent_hidden_dim: int = 256
    include_direct_lookup: bool = True
    representation_bits: int = 16
    functional_eval: bool = True
    activation_sequences: int = 4
    ppl_weight_mse_threshold: float = 2.0


@dataclass
class ExperimentConfig:
    model: ModelConfig
    data: DataConfig = dataclass_field(default_factory=DataConfig)
    field: FieldConfig = dataclass_field(default_factory=FieldConfig)
    train: TrainConfig = dataclass_field(default_factory=TrainConfig)
    evaluation: EvaluationConfig = dataclass_field(default_factory=EvaluationConfig)
    diagnostic: DiagnosticConfig = dataclass_field(default_factory=DiagnosticConfig)
    seed: int = 42
    output_dir: str = "outputs/spike"


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)
    return ExperimentConfig(
        model=ModelConfig(**raw["model"]),
        data=DataConfig(**raw.get("data", {})),
        field=FieldConfig(**raw.get("field", {})),
        train=TrainConfig(**raw.get("train", {})),
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        diagnostic=DiagnosticConfig(**raw.get("diagnostic", {})),
        seed=raw.get("seed", 42),
        output_dir=raw.get("output_dir", "outputs/spike"),
    )
