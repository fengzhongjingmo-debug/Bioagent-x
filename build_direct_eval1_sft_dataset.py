#!/usr/bin/env python3
"""Build answer-only SFT JSONL records from direct Biomni-Eval1 score outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_rows(records: list[dict[str, Any]], min_score: float) -> list[dict[str, Any]]:
    system = (
        "You are a biomedical benchmark solver. Answer directly and return only the final "
        "benchmark answer in <solution>...</solution>. Do not use tools or fabricate evidence."
    )
    rows = []
    for record in records:
        score = record.get("score")
        if not isinstance(score, (int, float)) or float(score) < min_score:
            continue
        if record.get("error"):
            continue
        parsed = str(record.get("parsed_answer") or "").strip()
        if not parsed:
            continue
        task_id = f"biomni_eval1_{record.get('task_name')}_{record.get('task_instance_id')}"
        rows.append(
            {
                "schema": "sft_eval1_direct_answer_only",
                "record_id": f"{record['record_id']}:sft",
                "task_id": task_id,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": record.get("prompt", "")},
                    {"role": "assistant", "content": f"<solution>{parsed}</solution>"},
                ],
                "metadata": {
                    "benchmark": "Biomni-Eval1",
                    "task_name": record.get("task_name"),
                    "task_instance_id": record.get("task_instance_id"),
                    "score": score,
                    "expected_answer": record.get("expected_answer"),
                },
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=1.0)
    args = parser.parse_args()

    records = read_json(args.results)
    if not isinstance(records, list):
        raise ValueError("--results must point to a direct score results.json list")
    rows = build_rows(records, min_score=args.min_score)
    write_jsonl(args.output_jsonl, rows)
    print(f"Wrote {len(rows)} direct Eval1 SFT records to {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
