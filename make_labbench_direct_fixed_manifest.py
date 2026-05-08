#!/usr/bin/env python3
"""Build fixed LabBench manifests for reproducible local direct-model eval."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_REPO = Path("$BIOAGENTX_ROOT")
DEFAULT_DATA_DIR = Path("$BIOMNI_UPSTREAM_ROOT/data/biomni_data/benchmark")
DEFAULT_OUT_DIR = Path("$BIOAGENTX_ROOT/outputs/fixed_direct_eval_manifests_20260503_v1")

FIXED100_COUNTS = {
    "DbQA": 20,
    "ProtocolQA": 16,
    "LitQA2": 16,
    "SuppQA": 16,
    "TableQA": 16,
    "FigQA": 16,
}
FIXED50_COUNTS = {
    "DbQA": 10,
    "ProtocolQA": 8,
    "LitQA2": 8,
    "SuppQA": 8,
    "TableQA": 8,
    "FigQA": 8,
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_manifest(repo: Path, data_dir: Path, counts: dict[str, int], manifest_name: str, seed: int) -> list[dict[str, Any]]:
    import sys

    sys.path.insert(0, str(repo))
    from biomni.task.lab_bench import lab_bench

    rows: list[dict[str, Any]] = []
    for dataset, count in counts.items():
        bench = lab_bench(path=str(data_dir), dataset=dataset)
        total = len(bench.query)
        if count > total:
            raise ValueError(f"requested {count} rows from {dataset}, but only {total} available")
        rng = np.random.default_rng(seed + sum(ord(ch) for ch in dataset))
        indices = sorted(int(i) for i in rng.choice(total, size=count, replace=False))
        for index in indices:
            example = bench.get_example(index)
            prompt = str(example["prompt"]).rstrip()
            row = {
                "schema": "labbench_direct_fixed_manifest_v1",
                "manifest_name": manifest_name,
                "benchmark": "LAB-Bench",
                "dataset": dataset,
                "index": index,
                "id": str(example.get("id")),
                "subtask": None if example.get("subtask") is None else str(example.get("subtask")),
                "prompt": prompt,
                "prompt_sha256": sha256_text(prompt),
                "expected_answer": str(example["answer"]).strip().upper(),
                "refrain_label": str(example.get("refrain_label", "")).strip().upper(),
                "selection_seed": seed,
                "selection_rule": "per-dataset seeded random sample without replacement, sorted by index",
                "prompt_builder": "Biomni_new biomni.task.lab_bench.lab_bench get_example, option shuffle seed=42",
                "data_dir": str(data_dir),
            }
            rows.append(row)

    rows.sort(key=lambda r: (str(r["dataset"]), int(r["index"])))
    for i, row in enumerate(rows):
        row["manifest_row_id"] = f"{manifest_name}:{i:04d}"
    return rows


def summarize(rows: list[dict[str, Any]], manifest_name: str, path: Path) -> dict[str, Any]:
    return {
        "schema": "labbench_direct_fixed_manifest_summary_v1",
        "manifest_name": manifest_name,
        "path": str(path),
        "records": len(rows),
        "by_dataset": dict(Counter(str(row["dataset"]) for row in rows)),
        "datasets": sorted(set(str(row["dataset"]) for row in rows)),
        "notes": [
            "SeqQA is excluded because a deterministic solver is reported separately.",
            "CloningScenarios is excluded from the fixed direct eval because it is slow and unusually long.",
            "Use this manifest for both raw and LoRA models; do not resample between ablation groups.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=20260503)
    args = parser.parse_args()

    specs = [
        ("labbench_direct_fixed50_v1", FIXED50_COUNTS),
        ("labbench_direct_fixed100_v1", FIXED100_COUNTS),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name, counts in specs:
        path = args.output_dir / f"{name}.jsonl"
        rows = build_manifest(args.repo, args.data_dir, counts, name, args.seed)
        write_jsonl(path, rows)
        summary = summarize(rows, name, path)
        (args.output_dir / f"{name}_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summaries.append(summary)
    combined = {"schema": "fixed_direct_eval_manifest_pack_v1", "manifests": summaries}
    (args.output_dir / "summary.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(combined, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

