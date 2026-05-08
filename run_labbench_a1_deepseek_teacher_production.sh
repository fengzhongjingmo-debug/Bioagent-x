#!/usr/bin/env bash
set -euo pipefail

# LAB-Bench teacher production:
# A1 + DeepSeek -> audit -> split clean_trace_sft / solution_only_sft / rejected.

BIOMNI_NEW="${BIOMNI_NEW:-$BIOAGENTX_ROOT}"
BIOMNI_OLD="${BIOMNI_OLD:-$BIOMNI_UPSTREAM_ROOT}"
UPSTREAM="${UPSTREAM:-$BIOMNI_UPSTREAM_ROOT}"
PY="${PY:-python}"

DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
DEEPSEEK_MODEL="${DEEPSEEK_MODEL:-deepseek-v4-pro}"
OUTPUT_DIR="${OUTPUT_DIR:-${BIOMNI_NEW}/outputs/labbench_a1_deepseek_teacher_v1}"
DATASETS="${DATASETS:-DbQA CloningScenarios}"
LIMIT="${LIMIT:-20}"
SAVE_PDF="${SAVE_PDF:-0}"
LABBENCH_DATA_PATH="${LABBENCH_DATA_PATH:-${BIOMNI_OLD}/data/biomni_data/benchmark}"

if [[ -f "${BIOMNI_OLD}/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${BIOMNI_OLD}/.env"
  set +a
fi
if [[ -z "${DEEPSEEK_API_KEY:-}" && -n "${OPENAI_API_KEY:-}" ]]; then
  DEEPSEEK_API_KEY="${OPENAI_API_KEY}"
fi
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "ERROR: DEEPSEEK_API_KEY or OPENAI_API_KEY is required." >&2
  exit 2
fi
SAVE_PDF_ARGS=()
if [[ "${SAVE_PDF}" == "1" ]]; then
  SAVE_PDF_ARGS=(--save-pdf)
fi

mkdir -p "${OUTPUT_DIR}"
if [[ ! -d "${LABBENCH_DATA_PATH}" ]]; then
  echo "ERROR: LABBENCH_DATA_PATH does not exist: ${LABBENCH_DATA_PATH}" >&2
  exit 2
fi

UPDATE_UPSTREAM="${UPDATE_UPSTREAM:-1}"
if [[ ! -d "${UPSTREAM}/.git" ]]; then
  git clone https://github.com/snap-stanford/Biomni.git "${UPSTREAM}"
elif [[ "${UPDATE_UPSTREAM}" == "1" ]]; then
  if ! git -C "${UPSTREAM}" pull; then
    echo "WARNING: git pull failed for ${UPSTREAM}; continuing with existing local checkout." >&2
  fi
else
  echo "[LAB-Bench] Skipping upstream git update: UPDATE_UPSTREAM=${UPDATE_UPSTREAM}"
fi

echo "[LAB-Bench] Running upstream A1 + DeepSeek teacher..."
echo "[LAB-Bench] A1 data path: ${BIOMNI_OLD}/data"
echo "[LAB-Bench] Benchmark data path: ${LABBENCH_DATA_PATH}"
cd "${UPSTREAM}"
# shellcheck disable=SC2086
PYTHONPATH="${UPSTREAM}:${BIOMNI_NEW}:${BIOMNI_OLD}" "${PY}" "${BIOMNI_NEW}/run_labbench_a1_trace_teacher.py" \
  --data-path "${BIOMNI_OLD}/data" \
  --benchmark-data-path "${LABBENCH_DATA_PATH}" \
  --output-dir "${OUTPUT_DIR}/raw" \
  --datasets ${DATASETS} \
  --model "${DEEPSEEK_MODEL}" \
  --source Custom \
  --base-url "${DEEPSEEK_BASE_URL}" \
  --api-key "${DEEPSEEK_API_KEY}" \
  --timeout-seconds 1200 \
  --limit "${LIMIT}" \
  "${SAVE_PDF_ARGS[@]}"

echo "[LAB-Bench] Auditing traces..."
"${PY}" "${BIOMNI_NEW}/audit_upstream_a1_trace_pilot.py" \
  --records-jsonl "${OUTPUT_DIR}/raw/records.jsonl" \
  --output-dir "${OUTPUT_DIR}/audit"

echo "[LAB-Bench] Exporting distillation splits..."
"${PY}" "${BIOMNI_NEW}/build_a1_pilot_distillation_exports.py" \
  --audit-dir "${OUTPUT_DIR}/audit" \
  --output-dir "${OUTPUT_DIR}/distill_exports"

echo
echo "=== LAB-Bench raw summary ==="
cat "${OUTPUT_DIR}/raw/summary.json"
echo
echo "=== LAB-Bench audit summary ==="
cat "${OUTPUT_DIR}/audit/summary.json"
echo
echo "=== LAB-Bench export summary ==="
cat "${OUTPUT_DIR}/distill_exports/summary.json"


