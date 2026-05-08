#!/usr/bin/env bash
set -euo pipefail

BIOAGENTX_ROOT="${BIOAGENTX_ROOT:-$PWD}"
BIOAGENTX_OUTPUT_DIR="${BIOAGENTX_OUTPUT_DIR:-$BIOAGENTX_ROOT/outputs}"
OUT_DIR="${OUT_DIR:-$BIOAGENTX_OUTPUT_DIR/vllm_a0_raw_8011}"
mkdir -p "$OUT_DIR"
cd "$BIOAGENTX_ROOT"

setsid nohup ./start_a0_vllm_service_8011.sh > "$OUT_DIR/server.log" 2>&1 < /dev/null &
echo "$!" > "$OUT_DIR/server.pid"
echo "started a0 vllm pid=$(cat "$OUT_DIR/server.pid") log=$OUT_DIR/server.log"
