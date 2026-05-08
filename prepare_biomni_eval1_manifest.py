#!/usr/bin/env python3
"""Prepare an offline Biomni-Eval1 pilot manifest from a local parquet or HF loader."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_REPO = Path("$BIOAGENTX_ROOT")
DEFAULT_TASK_FAMILIES = [
    "gwas_causal_gene",
    "lab_bench",
    "patient_gene_detection",
    "screen_gene_retrieval",
    "gwas_variant_prioritization",
    "rare_disease_diagnosis",
    "crispr_delivery",
]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_eval1_dataframe(input_parquet: Path | None, use_hf_loader: bool) -> pd.DataFrame:
    if input_parquet:
        if not input_parquet.exists():
            raise FileNotFoundError(f"Biomni-Eval1 parquet not found: {input_parquet}")
        return pd.read_parquet(input_parquet)

    if not use_hf_loader:
        raise ValueError("Provide --input-parquet or pass --use-hf-loader")

    from biomni.eval.biomni_eval1 import BiomniEval1

    evaluator = BiomniEval1()
    return evaluator.df.copy()


def discover_matching_tasks(df: pd.DataFrame, prefixes: list[str]) -> list[str]:
    task_names = sorted(str(x) for x in df["task_name"].unique().tolist())
    selected: list[str] = []
    for prefix in prefixes:
        matches = [name for name in task_names if name == prefix or name.startswith(prefix)]
        selected.extend(matches)
    return sorted(set(selected))


def build_tasks(df: pd.DataFrame, task_names: list[str], per_task: int, split: str | None) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for task_name in task_names:
        subset = df[df["task_name"] == task_name].copy()
        if split and "split" in subset.columns:
            split_subset = subset[subset["split"] == split]
            if len(split_subset):
                subset = split_subset
        if "task_instance_id" in subset.columns:
            subset = subset.sort_values(["task_instance_id"])
        for row_index, (_, row) in enumerate(subset.head(per_task).iterrows()):
            task_instance_id = int(row["task_instance_id"])
            tasks.append(
                {
                    "task_id": f"biomni_eval1_{task_name}_{task_instance_id}",
                    "benchmark": "biomni_eval1",
                    "task_family": "biomni_eval1",
                    "task_name": task_name,
                    "task_instance_id": task_instance_id,
                    "index": row_index,
                    "split": str(row.get("split", "")),
                    "expected_openclaw_skills": [],
                    "distillation_use": ["sft", "retrieval"],
                }
            )
    return tasks


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    tasks = {}
    for task_name, subset in df.groupby("task_name"):
        item = {"total": int(len(subset))}
        if "split" in subset.columns:
            item["splits"] = {str(k): int(v) for k, v in subset["split"].value_counts().to_dict().items()}
        tasks[str(task_name)] = item
    return {"instances": int(len(df)), "tasks": tasks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--input-parquet", type=Path, default=None)
    parser.add_argument("--use-hf-loader", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--per-task", type=int, default=2)
    parser.add_argument("--split", default=None)
    parser.add_argument("--task-prefixes", nargs="+", default=DEFAULT_TASK_FAMILIES)
    args = parser.parse_args()

    os.chdir(args.repo)
    os.environ["PYTHONPATH"] = str(args.repo) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = load_eval1_dataframe(args.input_parquet, args.use_hf_loader)
    task_names = discover_matching_tasks(df, args.task_prefixes)
    tasks = build_tasks(df, task_names, args.per_task, args.split)
    manifest = {
        "manifest_id": "biomni_eval1_pilot_tasks_v1",
        "description": "Auto-generated Biomni-Eval1 pilot manifest for baseline/teacher/distilled-Qwen score comparison.",
        "source_parquet": str(args.input_parquet) if args.input_parquet else "BiomniEval1 HF loader",
        "tasks": tasks,
    }
    write_json(args.output, manifest)

    summary = summarize(df)
    summary["selected_task_names"] = task_names
    summary["selected_tasks"] = len(tasks)
    if args.summary_output:
        write_json(args.summary_output, summary)

    logging.info("Loaded %d Eval1 rows across %d tasks", len(df), len(summary["tasks"]))
    logging.info("Wrote %d pilot tasks to %s", len(tasks), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
