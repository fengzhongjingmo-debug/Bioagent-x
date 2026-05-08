#!/usr/bin/env python3
"""Build SFT JSONL records from deterministic LabBench SeqQA solver outputs."""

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


def assistant_message(record: dict[str, Any], include_trajectory: bool) -> str:
    answer = str(record.get("parsed_answer") or record.get("solver_answer") or "").strip()
    if not include_trajectory:
        return f"<solution>{answer}</solution>"

    steps = record.get("trajectory") or []
    lines = ["<think>"]
    lines.extend(f"- {step}" for step in steps)
    lines.append("</think>")
    lines.append(f"<solution>{answer}</solution>")
    return "\n".join(lines)


def build_rows(records: list[dict[str, Any]], include_trajectory: bool, min_score: float) -> list[dict[str, Any]]:
    system = (
        "You are a deterministic biomedical sequence problem solver. For LabBench SeqQA, "
        "use exact sequence operations such as ORF scanning, translation, GC counting, "
        "PCR primer matching, and restriction-site analysis. Return the final answer in "
        "<solution>...</solution>."
    )
    rows = []
    for record in records:
        score = record.get("score")
        if not isinstance(score, (int, float)) or float(score) < min_score:
            continue
        if not record.get("parsed_answer"):
            continue
        rows.append(
            {
                "schema": "sft_labbench_seqqa_solver",
                "record_id": f"{record['record_id']}:sft",
                "task_id": record["record_id"],
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": record.get("question", "")},
                    {"role": "assistant", "content": assistant_message(record, include_trajectory)},
                ],
                "metadata": {
                    "benchmark": "LabBench",
                    "dataset": "SeqQA",
                    "solver_method": record.get("solver_method"),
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
    parser.add_argument("--include-trajectory", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    records = read_json(args.results)
    if not isinstance(records, list):
        raise ValueError("--results must point to a solver results.json list")
    rows = build_rows(records, include_trajectory=args.include_trajectory, min_score=args.min_score)
    write_jsonl(args.output_jsonl, rows)
    print(f"Wrote {len(rows)} SeqQA solver SFT records to {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
