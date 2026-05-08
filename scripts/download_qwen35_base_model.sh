#!/usr/bin/env bash
set -euo pipefail

# Download the raw Qwen3.5 base model used by the local services.
# Default target matches the paths used by the service scripts.
#
# Usage:
#   bash download_qwen35_base_model.sh
#   MODEL_ID=<hf-or-modelscope-id> TARGET_DIR="$MODEL_ROOT/Qwen3.5-9B" bash download_qwen35_base_model.sh
#
# Set MODEL_ID to the exact upstream model repo used in your environment if it
# differs from this placeholder. The backup intentionally does not bundle the
# 18 GiB base weights.

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-9B}"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
TARGET_DIR="${TARGET_DIR:-$MODEL_ROOT/Qwen3.5-9B}"

mkdir -p "$(dirname "$TARGET_DIR")"

if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$MODEL_ID" --local-dir "$TARGET_DIR" --local-dir-use-symlinks False
elif command -v modelscope >/dev/null 2>&1; then
  modelscope download --model "$MODEL_ID" --local_dir "$TARGET_DIR"
else
  echo "Neither huggingface-cli nor modelscope is available." >&2
  echo "Install one of them, then rerun. Example:" >&2
  echo "  pip install -U huggingface_hub" >&2
  exit 1
fi

echo "Downloaded model to: $TARGET_DIR"
