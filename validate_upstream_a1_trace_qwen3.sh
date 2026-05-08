#!/usr/bin/env bash
set -euo pipefail

# Validate whether upstream latest Biomni/A1 can export trainable
# action/observation-like traces when driven by Qwen3-30B.
#
# Required:
#   export QWEN3_BASE_URL="http://<school-server-ip>:8000/v1"
#
# Optional:
#   export QWEN3_MODEL="qwen3-30b-a3b-instruct-2507"
#   export QWEN3_API_KEY="EMPTY"
#   export PILOT_LIMIT="10"

QWEN3_MODEL="${QWEN3_MODEL:-qwen3-30b-a3b-instruct-2507}"
QWEN3_API_KEY="${QWEN3_API_KEY:-EMPTY}"
PILOT_LIMIT="${PILOT_LIMIT:-10}"

if [[ -z "${QWEN3_BASE_URL:-}" ]]; then
  echo "ERROR: QWEN3_BASE_URL is required, e.g. http://<school-server-ip>:8000/v1" >&2
  exit 2
fi

BIOMNI_NEW="$BIOAGENTX_ROOT"
UPSTREAM="$BIOMNI_UPSTREAM_ROOT"
PY="python"
OUT="${BIOMNI_NEW}/outputs/upstream_a1_trace_pilot_qwen3_30b_v1"

mkdir -p "${OUT}"

if [[ ! -d "${UPSTREAM}/.git" ]]; then
  git clone https://github.com/snap-stanford/Biomni.git "${UPSTREAM}"
else
  git -C "${UPSTREAM}" pull
fi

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

cd "${UPSTREAM}"

PYTHONPATH="${UPSTREAM}" "${PY}" "${BIOMNI_NEW}/run_upstream_a1_trace_pilot.py" \
  --queries-jsonl "${OUT}/queries.jsonl" \
  --output-dir "${OUT}/raw" \
  --data-path "${UPSTREAM}/data" \
  --model "${QWEN3_MODEL}" \
  --source Custom \
  --base-url "${QWEN3_BASE_URL}" \
  --api-key "${QWEN3_API_KEY}" \
  --limit "${PILOT_LIMIT}" \
  --save-pdf

cd "${BIOMNI_NEW}"

"${PY}" audit_upstream_a1_trace_pilot.py \
  --records-jsonl "${OUT}/raw/records.jsonl" \
  --output-dir "${OUT}/audit_raw"

echo
echo "=== Runner summary ==="
cat "${OUT}/raw/summary.json"
echo
echo "=== Trace audit summary ==="
cat "${OUT}/audit_raw/summary.json"
