#!/usr/bin/env bash
set -euo pipefail

# Run A1 only (S1 LoRA model) on fixed LabBench manifest-derived queries.
# Keeps agent pipeline fixed; only model endpoint/name is configured here.

BIOMNI_REPO="${BIOMNI_REPO:-$BIOAGENTX_ROOT}"
BIOMNI_NEW="${BIOMNI_NEW:-$BIOAGENTX_ROOT}"
PY="${PY:-python}"

MANIFEST_JSONL="${MANIFEST_JSONL:-${BIOMNI_NEW}/outputs/fixed_direct_eval_manifests_20260503_v1/labbench_direct_fixed50_v1.jsonl}"
QUERIES_JSONL="${QUERIES_JSONL:-${BIOMNI_NEW}/outputs/a01_agent_queries_20260503_v1/$(basename "${MANIFEST_JSONL}" .jsonl)_queries.jsonl}"

A1_BASE_URL="${A1_BASE_URL:-http://127.0.0.1:8012/v1}"
A1_MODEL="${A1_MODEL:-qwen35-s1}"
A1_API_KEY="${A1_API_KEY:-local_key}"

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

echo "[A1 1/3] build fixed queries from manifest"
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
A1_OUT="${BIOMNI_NEW}/outputs/a1_agent_${BASE_NAME}_${RUN_TAG}"

if [[ -n "${LIMIT}" ]]; then
  LIMIT_ARGS=(--limit "${LIMIT}")
else
  DEFAULT_LIMIT="$(wc -l < "${QUERIES_JSONL}")"
  LIMIT_ARGS=(--limit "${DEFAULT_LIMIT}")
fi

echo "[A1 2/3] health check: ${A1_BASE_URL%/}/models"
curl -fsS -H "Authorization: Bearer ${A1_API_KEY}" "${A1_BASE_URL%/}/models" >/dev/null

echo "[A1 3/3] run A1: ${A1_MODEL} @ ${A1_BASE_URL}"
cd "${BIOMNI_REPO}"
PYTHONPATH="${BIOMNI_REPO}" "${PY}" "${BIOMNI_NEW}/run_upstream_a1_trace_pilot.py" \
  --queries-jsonl "${QUERIES_JSONL}" \
  --output-dir "${A1_OUT}" \
  --data-path "${BIOMNI_NEW}/data" \
  --model "${A1_MODEL}" \
  --source Custom \
  --base-url "${A1_BASE_URL}" \
  --api-key "${A1_API_KEY}" \
  --timeout-seconds "${TIMEOUT_SECONDS}" \
  --agent-timeout-fallback-seconds "${AGENT_TIMEOUT_FALLBACK_SECONDS}" \
  --no-direct-fallback-on-timeout \
  --recursion-limit "${RECURSION_LIMIT}" \
  --rest-api-timeout-seconds "${REST_API_TIMEOUT_SECONDS}" \
  --expected-data-lake-files= \
  --resume \
  "${LIMIT_ARGS[@]}"

echo
echo "DONE A1"
echo "A1 output: ${A1_OUT}"
