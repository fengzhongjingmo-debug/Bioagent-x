#!/usr/bin/env python3
"""Build query JSONL for upstream A1 teacher production from Biomni-Eval1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_tasks(path: Path | None) -> tuple[set[int], set[tuple[str, int]] | None] | None:
    if path is None:
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    ids: set[int] = set()
    pairs: set[tuple[str, int]] = set()
    items: list[Any] = []
    if isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        for key in ("instance_ids", "ids", "tasks"):
            if key in obj and isinstance(obj[key], list):
                items = obj[key]
                break

    for item in items:
        if isinstance(item, dict):
            task_name = item.get("task_name")
            task_instance_id = item.get("task_instance_id")
            if task_name is not None and task_instance_id is not None:
                pairs.add((str(task_name), int(task_instance_id)))
                continue
            for key in ("instance_id", "id", "index"):
                if item.get(key) is not None:
                    ids.add(int(item[key]))
                    break
        else:
            ids.add(int(item))
    return ids, pairs if pairs else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--tasks-file", type=Path, default=None)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--task-name", default=None)
    args = parser.parse_args()

    df = pd.read_parquet(args.input_parquet)
    task_filter = load_tasks(args.tasks_file)
    if task_filter is not None:
        ids, pairs = task_filter
        if pairs:
            pair_series = list(zip(df["task_name"].astype(str), df["task_instance_id"].astype(int)))
            df = df[[pair in pairs for pair in pair_series]]
        elif ids:
            df = df[df["instance_id"].astype(int).isin(ids)]
    if args.task_name:
        df = df[df["task_name"] == args.task_name]
    if args.limit is not None:
        df = df.head(args.limit)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in df.to_dict(orient="records"):
            instance_id = int(row["instance_id"])
            task_name = str(row["task_name"])
            task_instance_id = row.get("task_instance_id")
            task_id = f"eval1_{task_name}_{instance_id}"
            query = str(row["prompt"]).strip()
            f.write(
                json.dumps(
                    {
                        "task_id": task_id,
                        "query": query,
                        "benchmark": "Biomni-Eval1",
                        "instance_id": instance_id,
                        "task_instance_id": int(task_instance_id)
                        if pd.notna(task_instance_id)
                        else None,
                        "task_name": task_name,
                        "answer": row.get("answer"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"Wrote {len(df)} Eval1 A1 queries to {args.output_jsonl}")


if __name__ == "__main__":
    main()
