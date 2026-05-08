#!/usr/bin/env bash
set -euo pipefail

# Run A0 only (raw model) on fixed LabBench manifest-derived queries.
# Keeps agent pipeline fixed; only model endpoint/name is configured here.

BIOMNI_REPO="${BIOMNI_REPO:-$BIOAGENTX_ROOT}"
BIOMNI_NEW="${BIOMNI_NEW:-$BIOAGENTX_ROOT}"
PY="${PY:-python}"

MANIFEST_JSONL="${MANIFEST_JSONL:-${BIOMNI_NEW}/outputs/fixed_direct_eval_manifests_20260503_v1/labbench_direct_fixed50_v1.jsonl}"
QUERIES_JSONL="${QUERIES_JSONL:-${BIOMNI_NEW}/outputs/a01_agent_queries_20260503_v1/$(basename "${MANIFEST_JSONL}" .jsonl)_queries.jsonl}"

A0_BASE_URL="${A0_BASE_URL:-http://127.0.0.1:8011/v1}"
A0_MODEL="${A0_MODEL:-qwen35-raw}"
A0_API_KEY="${A0_API_KEY:-local_key}"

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

echo "[A0 1/3] build fixed queries from manifest"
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
A0_OUT="${BIOMNI_NEW}/outputs/a0_agent_${BASE_NAME}_${RUN_TAG}"

if [[ -n "${LIMIT}" ]]; then
  LIMIT_ARGS=(--limit "${LIMIT}")
else
  DEFAULT_LIMIT="$(wc -l < "${QUERIES_JSONL}")"
  LIMIT_ARGS=(--limit "${DEFAULT_LIMIT}")
fi

echo "[A0 2/3] health check: ${A0_BASE_URL%/}/models"
curl -fsS -H "Authorization: Bearer ${A0_API_KEY}" "${A0_BASE_URL%/}/models" >/dev/null

echo "[A0 3/3] run A0: ${A0_MODEL} @ ${A0_BASE_URL}"
cd "${BIOMNI_REPO}"
PYTHONPATH="${BIOMNI_REPO}" "${PY}" "${BIOMNI_NEW}/run_upstream_a1_trace_pilot.py" \
  --queries-jsonl "${QUERIES_JSONL}" \
  --output-dir "${A0_OUT}" \
  --data-path "${BIOMNI_NEW}/data" \
  --model "${A0_MODEL}" \
  --source Custom \
  --base-url "${A0_BASE_URL}" \
  --api-key "${A0_API_KEY}" \
  --timeout-seconds "${TIMEOUT_SECONDS}" \
  --agent-timeout-fallback-seconds "${AGENT_TIMEOUT_FALLBACK_SECONDS}" \
  --no-direct-fallback-on-timeout \
  --recursion-limit "${RECURSION_LIMIT}" \
  --rest-api-timeout-seconds "${REST_API_TIMEOUT_SECONDS}" \
  --expected-data-lake-files= \
  --resume \
  "${LIMIT_ARGS[@]}"

echo
echo "DONE A0"
echo "A0 output: ${A0_OUT}"
