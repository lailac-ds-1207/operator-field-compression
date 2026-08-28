#!/usr/bin/env bash
set -euo pipefail

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q

mkdir -p "${HF_HOME:-/workspace/.cache/huggingface}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

ofc "${1:-configs/qwen2.5-0.5b-spike.yaml}"
