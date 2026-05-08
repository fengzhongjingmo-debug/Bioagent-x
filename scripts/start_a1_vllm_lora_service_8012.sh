#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
VLLM_CONDA_ENV="${VLLM_CONDA_ENV:?Set VLLM_CONDA_ENV to the vLLM conda env path}"
BIOAGENTX_ROOT="${BIOAGENTX_ROOT:-$PWD}"
BIOAGENTX_OUTPUT_DIR="${BIOAGENTX_OUTPUT_DIR:-$BIOAGENTX_ROOT/outputs}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
QWEN35_BASE_MODEL="${QWEN35_BASE_MODEL:-$MODEL_ROOT/Qwen3.5-9B}"
QWEN35_LORA_ADAPTER="${QWEN35_LORA_ADAPTER:-$BIOAGENTX_OUTPUT_DIR/qwen35_9b_lora_answer_only_v1}"

exec "${VLLM_CONDA_ENV}/bin/vllm" serve "$QWEN35_BASE_MODEL" \
  --served-model-name qwen35-base \
  --host 127.0.0.1 \
  --port 8012 \
  --api-key local_key \
  --dtype auto \
  --max-model-len 32768 \
  --enable-lora \
  --lora-modules "qwen35-s1=$QWEN35_LORA_ADAPTER"
