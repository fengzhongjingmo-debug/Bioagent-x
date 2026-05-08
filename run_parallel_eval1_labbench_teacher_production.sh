#!/usr/bin/env bash
set -euo pipefail

# Parallel teacher data production:
#   - Eval1 via upstream A1 + DeepSeek teacher
#   - LAB-Bench via upstream A1 + DeepSeek teacher
# Then audit and export clean_trace_sft / solution_only_sft for both.

BIOMNI_NEW="${BIOMNI_NEW:-$BIOAGENTX_ROOT}"
BIOMNI_OLD="${BIOMNI_OLD:-$BIOMNI_UPSTREAM_ROOT}"
UPSTREAM="${UPSTREAM:-$BIOMNI_UPSTREAM_ROOT}"
PY="${PY:-python}"

DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
DEEPSEEK_MODEL="${DEEPSEEK_MODEL:-deepseek-v4-pro}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${BIOMNI_NEW}/outputs/parallel_teacher_eval1_labbench_v1}"

EVAL1_TASKS_FILE="${EVAL1_TASKS_FILE:-${BIOMNI_NEW}/biomni_eval1_stratified_100_v1.json}"
EVAL1_LIMIT="${EVAL1_LIMIT:-20}"
LABBENCH_DATASETS="${LABBENCH_DATASETS:-DbQA CloningScenarios}"
LABBENCH_LIMIT="${LABBENCH_LIMIT:-20}"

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

mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/eval1" "${OUTPUT_ROOT}/labbench"

if [[ ! -d "${UPSTREAM}/.git" ]]; then
  git clone https://github.com/snap-stanford/Biomni.git "${UPSTREAM}"
else
  git -C "${UPSTREAM}" pull
fi

echo "Writing Eval1 query manifest..."
"${PY}" "${BIOMNI_NEW}/build_eval1_a1_queries.py" \
  --input-parquet "${BIOMNI_NEW}/data/biomni_eval1_dataset.parquet" \
  --tasks-file "${EVAL1_TASKS_FILE}" \
  --output-jsonl "${OUTPUT_ROOT}/eval1/queries.jsonl" \
  --limit "${EVAL1_LIMIT}"

run_eval1() {
  cd "${UPSTREAM}"
  PYTHONPATH="${UPSTREAM}:${BIOMNI_NEW}" "${PY}" "${BIOMNI_NEW}/run_upstream_a1_trace_pilot.py" \
    --queries-jsonl "${OUTPUT_ROOT}/eval1/queries.jsonl" \
    --output-dir "${OUTPUT_ROOT}/eval1/raw" \
    --data-path "${UPSTREAM}/data" \
    --model "${DEEPSEEK_MODEL}" \
    --source Custom \
    --base-url "${DEEPSEEK_BASE_URL}" \
    --api-key "${DEEPSEEK_API_KEY}" \
    --limit "${EVAL1_LIMIT}" \
    --save-pdf

  "${PY}" "${BIOMNI_NEW}/audit_upstream_a1_trace_pilot.py" \
    --records-jsonl "${OUTPUT_ROOT}/eval1/raw/records.jsonl" \
    --output-dir "${OUTPUT_ROOT}/eval1/audit"

  "${PY}" "${BIOMNI_NEW}/build_a1_pilot_distillation_exports.py" \
    --audit-dir "${OUTPUT_ROOT}/eval1/audit" \
    --output-dir "${OUTPUT_ROOT}/eval1/distill_exports"
}

run_labbench() {
  cd "${UPSTREAM}"
  # shellcheck disable=SC2086
  PYTHONPATH="${UPSTREAM}:${BIOMNI_NEW}:${BIOMNI_OLD}" "${PY}" "${BIOMNI_NEW}/run_labbench_a1_trace_teacher.py" \
    --data-path "${BIOMNI_OLD}/data" \
    --output-dir "${OUTPUT_ROOT}/labbench/raw" \
    --datasets ${LABBENCH_DATASETS} \
    --model "${DEEPSEEK_MODEL}" \
    --source Custom \
    --base-url "${DEEPSEEK_BASE_URL}" \
    --api-key "${DEEPSEEK_API_KEY}" \
    --timeout-seconds 1200 \
    --limit "${LABBENCH_LIMIT}" \
    --save-pdf

  "${PY}" "${BIOMNI_NEW}/audit_upstream_a1_trace_pilot.py" \
    --records-jsonl "${OUTPUT_ROOT}/labbench/raw/records.jsonl" \
    --output-dir "${OUTPUT_ROOT}/labbench/audit"

  "${PY}" "${BIOMNI_NEW}/build_a1_pilot_distillation_exports.py" \
    --audit-dir "${OUTPUT_ROOT}/labbench/audit" \
    --output-dir "${OUTPUT_ROOT}/labbench/distill_exports"
}

echo "Starting Eval1 and LAB-Bench teacher production..."
run_eval1 >"${OUTPUT_ROOT}/logs/eval1.log" 2>&1 &
eval1_pid=$!
run_labbench >"${OUTPUT_ROOT}/logs/labbench.log" 2>&1 &
labbench_pid=$!

echo "${eval1_pid}" >"${OUTPUT_ROOT}/logs/eval1.pid"
echo "${labbench_pid}" >"${OUTPUT_ROOT}/logs/labbench.pid"
echo "Eval1 PID: ${eval1_pid}"
echo "LAB-Bench PID: ${labbench_pid}"

wait "${eval1_pid}"
wait "${labbench_pid}"

echo
echo "=== Eval1 raw summary ==="
cat "${OUTPUT_ROOT}/eval1/raw/summary.json"
echo
echo "=== Eval1 audit summary ==="
cat "${OUTPUT_ROOT}/eval1/audit/summary.json"
echo
echo "=== Eval1 export summary ==="
cat "${OUTPUT_ROOT}/eval1/distill_exports/summary.json"
echo
echo "=== LAB-Bench raw summary ==="
cat "${OUTPUT_ROOT}/labbench/raw/summary.json"
echo
echo "=== LAB-Bench audit summary ==="
cat "${OUTPUT_ROOT}/labbench/audit/summary.json"
echo
echo "=== LAB-Bench export summary ==="
cat "${OUTPUT_ROOT}/labbench/distill_exports/summary.json"
