#!/usr/bin/env python3
"""Score A0/A1 agent records against fixed manifest-derived queries."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ANSWER_PATTERNS = [
    re.compile(r"\[ANSWER\]\s*([A-Z])\s*\[/ANSWER\]", re.I | re.S),
    re.compile(r"<solution>\s*(?:\[ANSWER\])?\s*([A-Z])\s*(?:\[/ANSWER\])?\s*</solution>", re.I | re.S),
    re.compile(r"<answer>\s*([A-Z])\s*</answer>", re.I | re.S),
    re.compile(r"(?:correct\s+answer|final\s+answer|answer)\s*(?:is|:)?\s*(?:option\s*)?([A-Z])\b", re.I),
    re.compile(r"\boption\s+([A-Z])\b", re.I),
    re.compile(r"^\s*([A-Z])\s*$", re.I | re.S),
]


def parse_answer(text: str) -> str:
    value = text or ""
    for pattern in ANSWER_PATTERNS:
        match = pattern.search(value)
        if match:
            return match.group(1).upper()
    tail = value.strip().splitlines()[-1] if value.strip() else ""
    match = re.search(r"\b([A-Z])\b", tail, re.I)
    return match.group(1).upper() if match and len(tail.strip()) <= 8 else ""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_query_index(path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        task_id = str(row["task_id"])
        index[task_id] = row
    return index


def answer_to_text(answer: Any) -> str:
    if isinstance(answer, str):
        return answer
    if isinstance(answer, list):
        if not answer:
            return ""
        last = answer[-1]
        if isinstance(last, str):
            return last
        return json.dumps(last, ensure_ascii=False)
    if isinstance(answer, dict):
        for key in ("final_answer", "answer", "response", "content"):
            value = answer.get(key)
            if isinstance(value, str):
                return value
        return json.dumps(answer, ensure_ascii=False)
    if answer is None:
        return ""
    return str(answer)


def score_run(records: list[dict[str, Any]], query_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, dict[str, float]] = defaultdict(lambda: {"records": 0, "correct": 0, "errors": 0})
    scored_records = 0
    correct = 0
    errors = 0
    missing_in_queries = 0

    for row in records:
        task_id = str(row.get("task_id", ""))
        meta = query_index.get(task_id)
        if meta is None:
            missing_in_queries += 1
            continue

        dataset = str(meta.get("dataset", "unknown"))
        by_dataset[dataset]["records"] += 1

        if row.get("error"):
            errors += 1
            by_dataset[dataset]["errors"] += 1

        expected = str(meta.get("expected_answer", "")).strip().upper()
        text = answer_to_text(row.get("answer"))
        pred = parse_answer(text)
        is_correct = bool(expected and pred == expected)
        scored_records += 1
        if is_correct:
            correct += 1
            by_dataset[dataset]["correct"] += 1

    by_dataset_out = {}
    for dataset, stats in sorted(by_dataset.items()):
        total = int(stats["records"])
        hit = int(stats["correct"])
        by_dataset_out[dataset] = {
            "records": total,
            "correct": hit,
            "errors": int(stats["errors"]),
            "mean_score": (hit / total) if total else None,
        }

    return {
        "records": len(records),
        "scored_records": scored_records,
        "correct": correct,
        "mean_score": (correct / scored_records) if scored_records else None,
        "errors": errors,
        "missing_in_queries": missing_in_queries,
        "by_dataset": by_dataset_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries-jsonl", type=Path, required=True)
    parser.add_argument("--a0-records", type=Path)
    parser.add_argument("--a1-records", type=Path)
    parser.add_argument("--left-records", type=Path)
    parser.add_argument("--right-records", type=Path)
    parser.add_argument("--left-label", default="a0")
    parser.add_argument("--right-label", default="a1")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    left_records = args.left_records or args.a0_records
    right_records = args.right_records or args.a1_records
    if left_records is None or right_records is None:
        raise SystemExit("Need --left-records/--right-records or legacy --a0-records/--a1-records")

    query_index = load_query_index(args.queries_jsonl)
    left = score_run(load_jsonl(left_records), query_index)
    right = score_run(load_jsonl(right_records), query_index)

    out = {
        "schema": "agent_compare_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "queries_jsonl": str(args.queries_jsonl),
        "left_label": args.left_label,
        "right_label": args.right_label,
        "left_records": str(left_records),
        "right_records": str(right_records),
        "left": left,
        "right": right,
        "delta_mean_score": (
            (right["mean_score"] - left["mean_score"])
            if left["mean_score"] is not None and right["mean_score"] is not None
            else None
        ),
    }
    out[args.left_label] = left
    out[args.right_label] = right

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
