#!/usr/bin/env python3
"""Build JSONL distillation datasets from Biomni trajectory runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_records(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        payload = read_json(path)
        if isinstance(payload, list):
            records.extend(payload)
        elif isinstance(payload, dict) and "records" in payload:
            records.extend(payload["records"])
        elif isinstance(payload, dict):
            records.append(payload)
        else:
            raise ValueError(f"Unsupported JSON payload: {path}")
    return records


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def compact(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated]"


def has_observation_errors(record: dict[str, Any]) -> bool:
    return bool(record.get("labels", {}).get("observation_errors"))


def passes_score_filter(record: dict[str, Any], min_score: float, include_failed_scores: bool) -> bool:
    score = record.get("score")
    if score is None:
        return True
    if include_failed_scores:
        return True
    return isinstance(score, (int, float)) and float(score) >= min_score


def retrieval_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "retrieval_selection",
        "record_id": record["record_id"] + ":retrieval",
        "task_id": record["task_id"],
        "input": record.get("user_query", ""),
        "target": {
            "selected_openclaw_skills": record.get("selected_openclaw_skills", []),
            "selected_know_how": record.get("selected_know_how", []),
            "selected_tools": record.get("selected_tools", []),
            "selected_libraries": record.get("selected_libraries", []),
            "selected_data_lake": record.get("selected_data_lake", []),
        },
        "labels": record.get("labels", {}),
    }


def sft_record(record: dict[str, Any], answer_limit: int) -> dict[str, Any]:
    system = (
        "You are Biomni/A1. Use migrated OpenClaw skills only as non-executable workflow/SOP "
        "guidance loaded through Biomni know_how. Use BioMCP only for external biomedical evidence "
        "when relevant. Do not fabricate execution results."
    )
    assistant = record.get("final_answer", "")
    return {
        "schema": "sft_openclaw_noexecute",
        "record_id": record["record_id"] + ":sft",
        "task_id": record["task_id"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": record.get("user_query", "")},
            {"role": "assistant", "content": compact(assistant, answer_limit)},
        ],
        "metadata": {
            "benchmark": record.get("benchmark"),
            "condition": record.get("condition"),
            "score": record.get("score"),
            "selected_openclaw_skills": record.get("selected_openclaw_skills", []),
        },
    }


def tool_use_record(record: dict[str, Any], observation_limit: int, answer_limit: int) -> dict[str, Any] | None:
    calls = record.get("biomcp_calls", [])
    if not calls:
        return None
    return {
        "schema": "tool_use_biomcp",
        "record_id": record["record_id"] + ":biomcp",
        "task_id": record["task_id"],
        "user_query": record.get("user_query", ""),
        "tool_calls": calls,
        "observations": [compact(str(obs), observation_limit) for obs in record.get("biomcp_observations", [])],
        "final_answer": compact(record.get("final_answer", ""), answer_limit),
        "labels": {
            "tool_needed": True,
            "correct_tool_call": None,
            "evidence_summarized_correctly": None,
            "external_evidence_separated_from_workflow_guidance": None,
        },
    }


def preference_records(before_records: list[dict[str, Any]], after_records: list[dict[str, Any]], answer_limit: int) -> list[dict[str, Any]]:
    before_by_id = {r.get("task_id"): r for r in before_records}
    rows = []
    for after in after_records:
        task_id = after.get("task_id")
        before = before_by_id.get(task_id)
        if not before:
            continue
        after_score = after.get("score")
        before_score = before.get("score")
        if isinstance(after_score, (int, float)) and isinstance(before_score, (int, float)) and after_score < before_score:
            continue
        rows.append(
            {
                "schema": "preference_before_after",
                "record_id": f"preference:{task_id}",
                "task_id": task_id,
                "user_query": after.get("user_query") or before.get("user_query", ""),
                "chosen": compact(after.get("final_answer", ""), answer_limit),
                "rejected": compact(before.get("final_answer", ""), answer_limit),
                "preference_label": "after preferred",
                "rationale": [
                    "more benchmark-aligned",
                    "better resource selection",
                    "more grounded use of migrated OpenClaw workflow/SOP guidance when selected",
                ],
                "scores": {"before": before_score, "after": after_score},
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="*", default=[])
    parser.add_argument("--before-results", type=Path, default=None)
    parser.add_argument("--after-results", type=Path, default=None)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument(
        "--schemas",
        nargs="+",
        default=["sft_openclaw_noexecute", "retrieval_selection", "tool_use_biomcp"],
        choices=["sft_openclaw_noexecute", "retrieval_selection", "tool_use_biomcp", "preference_before_after"],
    )
    parser.add_argument("--answer-limit", type=int, default=12000)
    parser.add_argument("--observation-limit", type=int, default=3000)
    parser.add_argument(
        "--include-observation-errors",
        action="store_true",
        help="Include records whose execution observations contain tool/network/API errors.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=1.0,
        help="Minimum score for scored benchmark records. Unscored no-execute records are kept.",
    )
    parser.add_argument(
        "--include-failed-scores",
        action="store_true",
        help="Include scored records below --min-score. Not recommended for SFT distillation.",
    )
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    records = iter_records(args.results) if args.results else []

    clean_records = [
        r
        for r in records
        if not r.get("error")
        and (args.include_observation_errors or not has_observation_errors(r))
        and passes_score_filter(r, args.min_score, args.include_failed_scores)
    ]

    if "retrieval_selection" in args.schemas:
        rows.extend(retrieval_record(r) for r in clean_records)
    if "sft_openclaw_noexecute" in args.schemas:
        rows.extend(sft_record(r, args.answer_limit) for r in clean_records if r.get("final_answer"))
    if "tool_use_biomcp" in args.schemas:
        for record in clean_records:
            row = tool_use_record(record, args.observation_limit, args.answer_limit)
            if row:
                rows.append(row)
    if "preference_before_after" in args.schemas:
        if not args.before_results or not args.after_results:
            raise ValueError("--before-results and --after-results are required for preference_before_after")
        before_records = iter_records([args.before_results])
        after_records = iter_records([args.after_results])
        rows.extend(preference_records(before_records, after_records, args.answer_limit))

    write_jsonl(args.output_jsonl, rows)
    print(f"Wrote {len(rows)} records to {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
