#!/usr/bin/env bash
set -euo pipefail

cd $BIOAGENTX_ROOT

export PYTHONPATH=$BIOAGENTX_ROOT
PYTHON=python

OUT_SCORE=outputs/biomni_eval1_direct_deepseek_all_no_seqqa_v1
OUT_MIX=outputs/distillation_mix_overnight_v1

"${PYTHON}" run_biomni_eval1_direct_score.py \
  --input-parquet data/biomni_eval1_dataset.parquet \
  --tasks-file biomni_eval1_all_no_seqqa_v1.json \
  --output-dir "${OUT_SCORE}" \
  --model deepseek-v4-pro \
  --env-file $BIOMNI_UPSTREAM_ROOT/.env \
  --workers 8 \
  --timeout-seconds 120 \
  --max-retries 1 \
  --temperature 0

"${PYTHON}" build_direct_eval1_sft_dataset.py \
  --results "${OUT_SCORE}/results.json" \
  --output-jsonl "${OUT_SCORE}/sft_eval1_direct_answer_only_clean.jsonl" \
  --min-score 1.0

"${PYTHON}" - <<'PY'
from pathlib import Path
import json

base = Path("$BIOAGENTX_ROOT")
inputs = [
    base / "outputs/biomni_eval1_direct_deepseek_all_no_seqqa_v1/sft_eval1_direct_answer_only_clean.jsonl",
    base / "outputs/seqqa_solver_distillation_v5/sft_labbench_seqqa_solver.jsonl",
]
out = base / "outputs/distillation_mix_overnight_v1/sft_eval1_all_direct_plus_seqqa_solver.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
n = 0
schemas = {}
with out.open("w", encoding="utf-8") as handle:
    for path in inputs:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            schema = row.get("schema", "unknown")
            schemas[schema] = schemas.get(schema, 0) + 1
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
summary = {
    "output": str(out),
    "records": n,
    "inputs": [str(path) for path in inputs],
    "schemas": schemas,
}
(out.parent / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
