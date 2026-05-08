#!/usr/bin/env bash
set -euo pipefail

BIOAGENTX_ROOT="${BIOAGENTX_ROOT:-$PWD}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
QWEN35_BASE_MODEL="${QWEN35_BASE_MODEL:-$MODEL_ROOT/Qwen3.5-9B}"
CONDA_SH="${CONDA_SH:-}"
QWEN_CONDA_ENV="${QWEN_CONDA_ENV:-llamafactory_qwen}"

cd "$BIOAGENTX_ROOT"
mkdir -p outputs/local_openai_compat_logs
if [ -n "$CONDA_SH" ]; then
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "$QWEN_CONDA_ENV"
fi

exec python -u "$BIOAGENTX_ROOT/serve_qwen_openai_compat.py" \
  --model-path "$QWEN35_BASE_MODEL" \
  --served-model-name qwen35-raw \
  --host 127.0.0.1 \
  --port 8011 \
  --max-new-tokens 128
