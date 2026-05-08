#!/usr/bin/env bash
set -euo pipefail

# Upload local Qwen3.5-related model artifacts to Hugging Face.
#
# Recommended use:
#   1. Upload only the distilled LoRA adapter first:
#      HF_REPO_ID=your-name/biomni-qwen35-s1-lora bash upload_qwen35_model_to_hf.sh
#
#   2. If you are allowed to redistribute the base model and really want to
#      upload it too:
#      INCLUDE_BASE_MODEL=1 HF_REPO_ID=your-name/biomni-qwen35-s1-with-base bash upload_qwen35_model_to_hf.sh
#
# Requirements:
#   huggingface-cli login
#   pip install -U huggingface_hub
#
# This script intentionally does not store tokens.

HF_REPO_ID="${HF_REPO_ID:?Set HF_REPO_ID, e.g. your-name/biomni-qwen35-s1-lora}"
HF_REPO_TYPE="${HF_REPO_TYPE:-model}"
BIOAGENTX_ROOT="${BIOAGENTX_ROOT:-$PWD}"
BIOAGENTX_OUTPUT_DIR="${BIOAGENTX_OUTPUT_DIR:-$BIOAGENTX_ROOT/outputs}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
LORA_DIR="${LORA_DIR:-$BIOAGENTX_OUTPUT_DIR/qwen35_9b_lora_answer_only_v1}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$MODEL_ROOT/Qwen3.5-9B}"
INCLUDE_BASE_MODEL="${INCLUDE_BASE_MODEL:-0}"

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "huggingface-cli not found. Install with: pip install -U huggingface_hub" >&2
  exit 1
fi

if [ ! -d "$LORA_DIR" ]; then
  echo "LoRA directory not found: $LORA_DIR" >&2
  exit 1
fi

huggingface-cli repo create "$HF_REPO_ID" --type "$HF_REPO_TYPE" --exist-ok

echo "Uploading LoRA adapter: $LORA_DIR -> $HF_REPO_ID"
huggingface-cli upload "$HF_REPO_ID" "$LORA_DIR" qwen35_9b_lora_answer_only_v1 --repo-type "$HF_REPO_TYPE"

if [ "$INCLUDE_BASE_MODEL" = "1" ]; then
  if [ ! -d "$BASE_MODEL_DIR" ]; then
    echo "Base model directory not found: $BASE_MODEL_DIR" >&2
    exit 1
  fi
  echo "Uploading base model: $BASE_MODEL_DIR -> $HF_REPO_ID"
  huggingface-cli upload "$HF_REPO_ID" "$BASE_MODEL_DIR" Qwen3.5-9B --repo-type "$HF_REPO_TYPE"
else
  echo "Skipped base model upload. Set INCLUDE_BASE_MODEL=1 to upload it."
fi

echo "Done: https://huggingface.co/$HF_REPO_ID"
