#!/usr/bin/env python3
"""Build conservative answer-only candidates from old Biomni LabBench outputs.

These old outputs do not contain A1 tool trajectories. This script therefore
only exports audit-ready answer candidates. It emits SFT records only when a
usable prompt/question field is present in the output row.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROMPT_KEYS = (
    "question",
    "prompt",
    "query",
    "input",
    "task_prompt",
    "problem",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
    return rows


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def get_prompt(row: dict[str, Any]) -> str:
    for key in PROMPT_KEYS:
        text = clean_text(row.get(key))
        if text:
            return text
    return ""


def is_high_quality(row: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    if row.get("correct") is not True:
        reasons.append("not_correct")
    if row.get("refrained") is True:
        reasons.append("refrained")
    if row.get("error") not in (None, "", False):
        reasons.append("has_error")

    answer = clean_text(row.get("answer"))
    prediction = clean_text(row.get("prediction_for_metrics") or row.get("prediction"))
    if answer and prediction and answer != prediction:
        reasons.append("prediction_answer_mismatch")

    raw_response = clean_text(row.get("raw_response"))
    if len(raw_response) < 20:
        reasons.append("missing_or_tiny_raw_response")

    lower = raw_response.lower()
    bad_terms = (
        "traceback",
        "exception",
        "tool call failed",
        "permission denied",
        "rate limit",
        "api error",
        "timeout",
    )
    if any(term in lower for term in bad_terms):
        reasons.append("bad_failure_text")

    return len(reasons) == 0, reasons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labbench-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "old_biomni_labbench_answer_candidates_audit.jsonl"
    sft_path = args.output_dir / "old_biomni_labbench_answer_only_sft.jsonl"
    reject_path = args.output_dir / "old_biomni_labbench_answer_candidates_rejected.jsonl"
    summary_path = args.output_dir / "summary.json"

    audit_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    scanned = 0
    reason_counts: Counter[str] = Counter()
    kept_by_dataset: Counter[str] = Counter()
    sft_by_dataset: Counter[str] = Counter()

    for path in sorted(args.labbench_dir.glob("*.jsonl")):
        for row in load_jsonl(path):
            scanned += 1
            ok, reasons = is_high_quality(row)
            dataset = str(row.get("dataset") or path.stem)
            rid = str(row.get("id") or row.get("index") or scanned)
            prompt = get_prompt(row)

            if not ok:
                for reason in reasons:
                    reason_counts[reason] += 1
                rejected.append(
                    {
                        "source_file": str(path),
                        "dataset": dataset,
                        "id": rid,
                        "reasons": reasons,
                    }
                )
                continue

            candidate = {
                "schema": "old_biomni_labbench_answer_candidate",
                "source_file": str(path),
                "dataset": dataset,
                "id": rid,
                "index": row.get("index"),
                "subtask": row.get("subtask"),
                "answer": row.get("answer"),
                "prediction": row.get("prediction_for_metrics") or row.get("prediction"),
                "elapsed_seconds": row.get("elapsed_seconds"),
                "raw_response": row.get("raw_response"),
                "has_prompt": bool(prompt),
            }
            audit_rows.append(candidate)
            kept_by_dataset[dataset] += 1

            if prompt:
                sft_rows.append(
                    {
                        "schema": "old_biomni_labbench_answer_only",
                        "source": "old_biomni_labbench",
                        "dataset": dataset,
                        "id": rid,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {
                                "role": "assistant",
                                "content": clean_text(row.get("raw_response")),
                            },
                        ],
                    }
                )
                sft_by_dataset[dataset] += 1
            else:
                reason_counts["kept_but_missing_prompt_for_sft"] += 1

    with audit_path.open("w", encoding="utf-8") as f:
        for row in audit_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with sft_path.open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with reject_path.open("w", encoding="utf-8") as f:
        for row in rejected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "scanned_records": scanned,
        "answer_candidates": len(audit_rows),
        "sft_records_with_prompt": len(sft_rows),
        "rejected_records": len(rejected),
        "audit_path": str(audit_path),
        "sft_path": str(sft_path),
        "reject_path": str(reject_path),
        "kept_by_dataset": dict(sorted(kept_by_dataset.items())),
        "sft_by_dataset": dict(sorted(sft_by_dataset.items())),
        "reasons": dict(reason_counts.most_common()),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
