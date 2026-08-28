#!/usr/bin/env bash
set -euo pipefail

python -m pip install -e ".[dev]"
python -m pytest -q

mkdir -p "${HF_HOME:-/workspace/.cache/huggingface}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

ofc-diagnose "${1:-configs/g0-single-tensor-diagnostic.yaml}"

