from __future__ import annotations

from pathlib import Path

import torch

from .config import DataConfig


def load_sequences(config: DataConfig, tokenizer) -> list[torch.Tensor]:
    if config.local_text_file:
        text = Path(config.local_text_file).read_text(encoding="utf-8")
    else:
        from datasets import load_dataset

        dataset = load_dataset(config.dataset, config.subset, split=config.split)
        text = "\n\n".join(item for item in dataset[config.text_column] if item.strip())
    token_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    needed = config.sequence_length * config.max_sequences
    token_ids = token_ids[:needed]
    return [
        token_ids[start : start + config.sequence_length].unsqueeze(0)
        for start in range(0, len(token_ids) - config.sequence_length + 1, config.sequence_length)
    ][: config.max_sequences]

