#!/usr/bin/env python3
"""Create an all-no-SeqQA Biomni-Eval1 manifest for direct overnight scoring."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import pandas as pd


repo = Path("$BIOAGENTX_ROOT")
df = pd.read_parquet(repo / "data/biomni_eval1_dataset.parquet")
df = df[df["task_name"] != "lab_bench_seqqa"].copy()
df = df.sort_values(["task_name", "task_instance_id"])

tasks = []
for _, row in df.iterrows():
    task_name = str(row["task_name"])
    task_instance_id = int(row["task_instance_id"])
    tasks.append(
        {
            "task_id": f"biomni_eval1_{task_name}_{task_instance_id}",
            "benchmark": "biomni_eval1",
            "task_family": "biomni_eval1",
            "task_name": task_name,
            "task_instance_id": task_instance_id,
            "split": str(row.get("split", "")),
            "expected_openclaw_skills": [],
            "distillation_use": ["sft"],
        }
    )

manifest = {
    "manifest_id": "biomni_eval1_all_no_seqqa_v1",
    "description": (
        "All Biomni-Eval1 instances except lab_bench_seqqa for overnight direct "
        "DeepSeek answer-only reference and clean SFT export."
    ),
    "tasks": tasks,
}
summary = {
    "selected_tasks": len(tasks),
    "counts_by_task": dict(collections.Counter(task["task_name"] for task in tasks)),
}

(repo / "biomni_eval1_all_no_seqqa_v1.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
(repo / "outputs/biomni_eval1_all_no_seqqa_v1_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
