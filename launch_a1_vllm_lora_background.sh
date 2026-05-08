#!/usr/bin/env bash
set -euo pipefail

BIOAGENTX_ROOT="${BIOAGENTX_ROOT:-$PWD}"
BIOAGENTX_OUTPUT_DIR="${BIOAGENTX_OUTPUT_DIR:-$BIOAGENTX_ROOT/outputs}"
OUT_DIR="${OUT_DIR:-$BIOAGENTX_OUTPUT_DIR/vllm_a1_lora_8012}"
mkdir -p "$OUT_DIR"
cd "$BIOAGENTX_ROOT"

setsid nohup ./start_a1_vllm_lora_service_8012.sh > "$OUT_DIR/server.log" 2>&1 < /dev/null &
echo "$!" > "$OUT_DIR/server.pid"
echo "started a1 vllm lora pid=$(cat "$OUT_DIR/server.pid") log=$OUT_DIR/server.log"
