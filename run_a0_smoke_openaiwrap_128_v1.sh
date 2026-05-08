#!/usr/bin/env bash
set -euo pipefail
cd $BIOAGENTX_ROOT
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate biomni_e1
exec env \
  LIMIT=1 \
  RUN_TAG=openaiwrap_smoke_raw_128_v1 \
  A0_BASE_URL=http://127.0.0.1:8011/v1 \
  A0_MODEL=qwen35-raw \
  bash $BIOAGENTX_ROOT/run_a0_agent_fixed_labbench.sh
