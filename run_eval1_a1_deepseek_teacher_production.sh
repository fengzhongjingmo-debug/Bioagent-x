#!/usr/bin/env bash
set -euo pipefail

# Eval1 teacher production:
# A1 + DeepSeek -> audit -> split clean_trace_sft / solution_only_sft / rejected.

BIOMNI_NEW="${BIOMNI_NEW:-$BIOAGENTX_ROOT}"
BIOMNI_OLD="${BIOMNI_OLD:-$BIOMNI_UPSTREAM_ROOT}"
UPSTREAM="${UPSTREAM:-$BIOMNI_UPSTREAM_ROOT}"
PY="${PY:-python}"

DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
DEEPSEEK_MODEL="${DEEPSEEK_MODEL:-deepseek-v4-pro}"
OUTPUT_DIR="${OUTPUT_DIR:-${BIOMNI_NEW}/outputs/eval1_a1_deepseek_teacher_v1}"
TASKS_FILE="${TASKS_FILE:-${BIOMNI_NEW}/biomni_eval1_stratified_100_v1.json}"
LIMIT="${LIMIT:-20}"
SAVE_PDF="${SAVE_PDF:-0}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-360}"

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

UPDATE_UPSTREAM="${UPDATE_UPSTREAM:-1}"
if [[ ! -d "${UPSTREAM}/.git" ]]; then
  git clone https://github.com/snap-stanford/Biomni.git "${UPSTREAM}"
elif [[ "${UPDATE_UPSTREAM}" == "1" ]]; then
  if ! git -C "${UPSTREAM}" pull; then
    echo "WARNING: git pull failed for ${UPSTREAM}; continuing with existing local checkout." >&2
  fi
else
  echo "[Eval1] Skipping upstream git update: UPDATE_UPSTREAM=${UPDATE_UPSTREAM}"
fi

echo "[Eval1] Building A1 query manifest..."
"${PY}" "${BIOMNI_NEW}/build_eval1_a1_queries.py" \
  --input-parquet "${BIOMNI_NEW}/data/biomni_eval1_dataset.parquet" \
  --tasks-file "${TASKS_FILE}" \
  --output-jsonl "${OUTPUT_DIR}/queries.jsonl" \
  --limit "${LIMIT}"

echo "[Eval1] Running upstream A1 + DeepSeek teacher..."
cd "${UPSTREAM}"
PYTHONPATH="${UPSTREAM}:${BIOMNI_NEW}" "${PY}" "${BIOMNI_NEW}/run_upstream_a1_trace_pilot.py" \
  --queries-jsonl "${OUTPUT_DIR}/queries.jsonl" \
  --output-dir "${OUTPUT_DIR}/raw" \
  --data-path "${UPSTREAM}/data" \
  --model "${DEEPSEEK_MODEL}" \
  --source Custom \
  --base-url "${DEEPSEEK_BASE_URL}" \
  --api-key "${DEEPSEEK_API_KEY}" \
  --limit "${LIMIT}" \
  --timeout-seconds "${TIMEOUT_SECONDS}" \
  "${SAVE_PDF_ARGS[@]}"

echo "[Eval1] Auditing traces..."
"${PY}" "${BIOMNI_NEW}/audit_upstream_a1_trace_pilot.py" \
  --records-jsonl "${OUTPUT_DIR}/raw/records.jsonl" \
  --output-dir "${OUTPUT_DIR}/audit"

echo "[Eval1] Exporting distillation splits..."
"${PY}" "${BIOMNI_NEW}/build_a1_pilot_distillation_exports.py" \
  --audit-dir "${OUTPUT_DIR}/audit" \
  --output-dir "${OUTPUT_DIR}/distill_exports"

echo
echo "=== Eval1 raw summary ==="
cat "${OUTPUT_DIR}/raw/summary.json"
echo
echo "=== Eval1 audit summary ==="
cat "${OUTPUT_DIR}/audit/summary.json"
echo
echo "=== Eval1 export summary ==="
cat "${OUTPUT_DIR}/distill_exports/summary.json"
