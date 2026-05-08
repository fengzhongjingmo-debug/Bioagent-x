#!/usr/bin/env bash
set -euo pipefail

# B/C LabBench fixed-manifest compare runner.
# B = A1 + raw Qwen
# C = A1 + distilled Qwen
# Keep the A1 harness fixed and vary only endpoint/model.

BIOMNI_REPO="${BIOMNI_REPO:-$BIOAGENTX_ROOT}"
BIOMNI_NEW="${BIOMNI_NEW:-$BIOAGENTX_ROOT}"
PY="${PY:-python}"

MANIFEST_JSONL="${MANIFEST_JSONL:-${BIOMNI_NEW}/outputs/fixed_direct_eval_manifests_20260503_v1/labbench_direct_fixed50_v1.jsonl}"
QUERIES_JSONL="${QUERIES_JSONL:-${BIOMNI_NEW}/outputs/bc_agent_queries_20260506_v1/$(basename "${MANIFEST_JSONL}" .jsonl)_queries.jsonl}"

RAW_BASE_URL="${RAW_BASE_URL:-http://127.0.0.1:8011/v1}"
DISTILLED_BASE_URL="${DISTILLED_BASE_URL:-http://127.0.0.1:8012/v1}"
RAW_MODEL="${RAW_MODEL:-qwen35-raw}"
DISTILLED_MODEL="${DISTILLED_MODEL:-qwen35-s1}"
RAW_API_KEY="${RAW_API_KEY:-local_key}"
DISTILLED_API_KEY="${DISTILLED_API_KEY:-local_key}"

LIMIT="${LIMIT:-}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-240}"
AGENT_TIMEOUT_FALLBACK_SECONDS="${AGENT_TIMEOUT_FALLBACK_SECONDS:-${TIMEOUT_SECONDS}}"
RECURSION_LIMIT="${RECURSION_LIMIT:-50}"
REST_API_TIMEOUT_SECONDS="${REST_API_TIMEOUT_SECONDS:-30}"
RUN_TAG="${RUN_TAG:-v1}"

if [[ ! -f "${MANIFEST_JSONL}" ]]; then
  echo "ERROR: manifest not found: ${MANIFEST_JSONL}" >&2
  exit 2
fi

mkdir -p "$(dirname "${QUERIES_JSONL}")"

echo "[1/4] build fixed LabBench queries from manifest"
"${PY}" - <<'PY' "${MANIFEST_JSONL}" "${QUERIES_JSONL}"
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.parent.mkdir(parents=True, exist_ok=True)

rows = 0
with src.open("r", encoding="utf-8", errors="replace") as f, dst.open("w", encoding="utf-8") as g:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        o = {
            "task_id": r["manifest_row_id"],
            "query": r["prompt"],
            "expected_answer": str(r["expected_answer"]).strip().upper(),
            "dataset": r["dataset"],
            "manifest_row_id": r["manifest_row_id"],
        }
        g.write(json.dumps(o, ensure_ascii=False) + "\n")
        rows += 1
print(f"wrote {rows} queries -> {dst}")
PY

BASE_NAME="$(basename "${MANIFEST_JSONL}" .jsonl)"
B_OUT="${BIOMNI_NEW}/outputs/b_agent_${BASE_NAME}_${RUN_TAG}"
C_OUT="${BIOMNI_NEW}/outputs/c_agent_${BASE_NAME}_${RUN_TAG}"

if [[ -n "${LIMIT}" ]]; then
  LIMIT_ARGS=(--limit "${LIMIT}")
else
  DEFAULT_LIMIT="$(wc -l < "${QUERIES_JSONL}")"
  LIMIT_ARGS=(--limit "${DEFAULT_LIMIT}")
fi

COMMON_ARGS=(
  --queries-jsonl "${QUERIES_JSONL}"
  --data-path "${BIOMNI_NEW}/data"
  --source Custom
  --timeout-seconds "${TIMEOUT_SECONDS}"
  --agent-timeout-fallback-seconds "${AGENT_TIMEOUT_FALLBACK_SECONDS}"
  --no-direct-fallback-on-timeout
  --recursion-limit "${RECURSION_LIMIT}"
  --rest-api-timeout-seconds "${REST_API_TIMEOUT_SECONDS}"
  --expected-data-lake-files=
  --resume
  "${LIMIT_ARGS[@]}"
)

echo "[2/4] run B = A1 + raw: ${RAW_MODEL} @ ${RAW_BASE_URL}"
cd "${BIOMNI_REPO}"
curl -fsS -H "Authorization: Bearer ${RAW_API_KEY}" "${RAW_BASE_URL%/}/models" >/dev/null
PYTHONPATH="${BIOMNI_REPO}" "${PY}" "${BIOMNI_NEW}/run_upstream_a1_trace_pilot.py" \
  "${COMMON_ARGS[@]}" \
  --output-dir "${B_OUT}" \
  --model "${RAW_MODEL}" \
  --base-url "${RAW_BASE_URL}" \
  --api-key "${RAW_API_KEY}"

echo "[3/4] run C = A1 + distilled: ${DISTILLED_MODEL} @ ${DISTILLED_BASE_URL}"
curl -fsS -H "Authorization: Bearer ${DISTILLED_API_KEY}" "${DISTILLED_BASE_URL%/}/models" >/dev/null
PYTHONPATH="${BIOMNI_REPO}" "${PY}" "${BIOMNI_NEW}/run_upstream_a1_trace_pilot.py" \
  "${COMMON_ARGS[@]}" \
  --output-dir "${C_OUT}" \
  --model "${DISTILLED_MODEL}" \
  --base-url "${DISTILLED_BASE_URL}" \
  --api-key "${DISTILLED_API_KEY}"

echo "[4/4] score B/C"
"${PY}" "${BIOMNI_NEW}/score_a01_agent_records.py" \
  --queries-jsonl "${QUERIES_JSONL}" \
  --left-label b_raw_a1 \
  --right-label c_distilled_a1 \
  --left-records "${B_OUT}/records.jsonl" \
  --right-records "${C_OUT}/records.jsonl" \
  --output-json "${BIOMNI_NEW}/outputs/bc_agent_compare_${BASE_NAME}_${RUN_TAG}.json"

echo
echo "DONE B/C"
echo "B output: ${B_OUT}"
echo "C output: ${C_OUT}"
echo "Compare:  ${BIOMNI_NEW}/outputs/bc_agent_compare_${BASE_NAME}_${RUN_TAG}.json"
