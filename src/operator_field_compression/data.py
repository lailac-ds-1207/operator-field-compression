from __future__ import annotations

from pathlib import Path

import torch

from .config import DataConfig


def load_sequences(config: DataConfig, tokenizer) -> list[torch.Tensor]:
    if config.local_text_file:
        texts = Path(config.local_text_file).read_text(encoding="utf-8").splitlines()
    else:
        from datasets import load_dataset

        dataset = load_dataset(config.dataset, config.subset, split=config.split)
        texts = dataset[config.text_column]
    needed = config.sequence_length * config.max_sequences
    pieces: list[torch.Tensor] = []
    collected = 0
    for text in texts:
        if not text.strip():
            continue
        ids = tokenizer(
            text + "\n\n",
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        piece = torch.tensor(ids, dtype=torch.long)
        pieces.append(piece)
        collected += piece.numel()
        if collected >= needed:
            break
    if not pieces:
        return []
    token_ids = torch.cat(pieces)
    token_ids = token_ids[:needed]
    return [
        token_ids[start : start + config.sequence_length].unsqueeze(0)
        for start in range(0, len(token_ids) - config.sequence_length + 1, config.sequence_length)
    ][: config.max_sequences]
