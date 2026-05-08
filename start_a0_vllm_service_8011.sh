#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
VLLM_CONDA_ENV="${VLLM_CONDA_ENV:?Set VLLM_CONDA_ENV to the vLLM conda env path}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
QWEN35_BASE_MODEL="${QWEN35_BASE_MODEL:-$MODEL_ROOT/Qwen3.5-9B}"

exec "${VLLM_CONDA_ENV}/bin/vllm" serve "$QWEN35_BASE_MODEL" \
  --served-model-name qwen35-raw \
  --host 127.0.0.1 \
  --port 8011 \
  --api-key local_key \
  --dtype auto \
  --max-model-len 32768
