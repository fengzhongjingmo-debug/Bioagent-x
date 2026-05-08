#!/usr/bin/env bash
set -euo pipefail

# Validate whether upstream latest Biomni/A1 can export trainable
# action/observation-like traces when driven by DeepSeek teacher API.
#
# Required:
#   export DEEPSEEK_API_KEY="..."
# or:
#   export OPENAI_API_KEY="..."
#
# Optional:
#   export DEEPSEEK_BASE_URL="https://api.deepseek.com"
#   export DEEPSEEK_MODEL="deepseek-v4-pro"
#   export PILOT_LIMIT="10"
#   export TRACE_OUTPUT_DIR="/path/to/output"
#   export TRACE_QUERIES_JSONL="/path/to/custom_queries.jsonl"

DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
DEEPSEEK_MODEL="${DEEPSEEK_MODEL:-deepseek-v4-pro}"
PILOT_LIMIT="${PILOT_LIMIT:-10}"
BIOMNI_NEW="$BIOAGENTX_ROOT"

if [[ -z "${DEEPSEEK_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" && -f "${BIOMNI_NEW}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${BIOMNI_NEW}/.env"
  set +a
fi

if [[ -z "${DEEPSEEK_API_KEY:-}" && -n "${OPENAI_API_KEY:-}" ]]; then
  DEEPSEEK_API_KEY="${OPENAI_API_KEY}"
fi

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "ERROR: DEEPSEEK_API_KEY or OPENAI_API_KEY is required." >&2
  exit 2
fi

DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY//$'\r'/}"
if printf '%s' "${DEEPSEEK_API_KEY}" | LC_ALL=C grep -q '[^ -~]'; then
  echo "ERROR: API key contains non-ASCII characters. Replace the placeholder with the real DeepSeek key." >&2
  exit 2
fi
if [[ "${DEEPSEEK_API_KEY}" == *"你的"* || "${DEEPSEEK_API_KEY}" == *"真实"* || "${DEEPSEEK_API_KEY}" == "EMPTY" ]]; then
  echo "ERROR: API key looks like a placeholder. Export the real DeepSeek key or fix $BIOAGENTX_ROOT/.env." >&2
  exit 2
fi

UPSTREAM="$BIOMNI_UPSTREAM_ROOT"
PY="python"
OUT="${TRACE_OUTPUT_DIR:-${BIOMNI_NEW}/outputs/upstream_a1_trace_pilot_deepseek_teacher_v1}"

mkdir -p "${OUT}"

if [[ ! -d "${UPSTREAM}/.git" ]]; then
  git clone https://github.com/snap-stanford/Biomni.git "${UPSTREAM}"
else
  git -C "${UPSTREAM}" pull
fi

if [[ -n "${TRACE_QUERIES_JSONL:-}" ]]; then
  cp "${TRACE_QUERIES_JSONL}" "${OUT}/queries.jsonl"
else
  cat > "${OUT}/queries.jsonl" <<'EOF'
{"task_id":"pilot_dbqa_currarino","query":"Using available biomedical databases, identify the most likely gene associated with Currarino syndrome / Currarino triad. Return the final answer clearly."}
{"task_id":"pilot_dbqa_marfan","query":"Using available biomedical databases, identify the gene most strongly associated with Marfan syndrome. Return the final answer clearly."}
{"task_id":"pilot_gwas_coloc","query":"Plan a GWAS and eQTL colocalization analysis for a disease locus. Include harmonization, LD region definition, posterior interpretation, and validation checks."}
{"task_id":"pilot_crispr_screen","query":"Plan a MAGeCK-style pooled CRISPR knockout screen analysis from pre-treatment and post-treatment guide count tables. Include QC, replicate checks, and hit prioritization."}
{"task_id":"pilot_rare_disease","query":"Given a patient with syndromic developmental delay, craniofacial abnormalities, and suspected monogenic disease, outline a database-driven rare disease diagnosis workflow and final reporting structure."}
{"task_id":"pilot_variant_prioritization","query":"Plan variant prioritization for a rare Mendelian disease case from VCF and phenotype terms. Include filtering, inheritance models, pathogenicity evidence, and final candidate ranking."}
{"task_id":"pilot_screen_gene","query":"Given a CRISPR screen hit list and phenotype, outline how to identify the most plausible causal gene using dependency, pathway, and literature evidence."}
{"task_id":"pilot_delivery","query":"Plan delivery strategy selection for an in vivo CRISPR therapy, including tissue tropism, payload size, immunogenicity, and safety validation."}
{"task_id":"pilot_single_cell","query":"Plan a single-cell RNA-seq analysis workflow from raw count matrix to annotated cell types and differential expression."}
{"task_id":"pilot_atac","query":"Plan an ATAC-seq analysis workflow including QC, peak calling, motif enrichment, footprinting, and interpretation."}
EOF
fi

cd "${UPSTREAM}"

PYTHONPATH="${UPSTREAM}" "${PY}" "${BIOMNI_NEW}/run_upstream_a1_trace_pilot.py" \
  --queries-jsonl "${OUT}/queries.jsonl" \
  --output-dir "${OUT}/raw" \
  --data-path "${UPSTREAM}/data" \
  --model "${DEEPSEEK_MODEL}" \
  --source Custom \
  --base-url "${DEEPSEEK_BASE_URL}" \
  --api-key "${DEEPSEEK_API_KEY}" \
  --limit "${PILOT_LIMIT}" \
  --save-pdf

cd "${BIOMNI_NEW}"

"${PY}" audit_upstream_a1_trace_pilot.py \
  --records-jsonl "${OUT}/raw/records.jsonl" \
  --output-dir "${OUT}/audit"

echo
echo "=== Runner summary ==="
cat "${OUT}/raw/summary.json"
echo
echo "=== Trace audit summary ==="
cat "${OUT}/audit/summary.json"
