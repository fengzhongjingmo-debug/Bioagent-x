#!/usr/bin/env python3
"""Export usable SFT records from an upstream A1 trace pilot audit.

Outputs:
  - clean_trace_sft.jsonl: records from clean trace candidates, preserving the
    conversation as chat messages.
  - solution_only_sft.jsonl: records that were rejected only because they had no
    observation/tool trace, but do contain a final solution.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


SOLUTION_TAG_RE = re.compile(
    r"<solution\b[^>]*>(.*?)</solution>|<solution\b[^>]*>(.*?)$",
    re.I | re.S,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def extract_solution(text: str) -> str:
    matches = []
    for match in SOLUTION_TAG_RE.finditer(text):
        val = next((x for x in match.groups() if x), "")
        val = val.strip()
        if val:
            matches.append(val)
    return matches[-1] if matches else ""


def conversation_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    trace = record.get("trace_like_attrs") or {}
    state = trace.get("_conversation_state") or {}
    raw_messages = state.get("messages") or []
    messages: list[dict[str, str]] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        msg_type = msg.get("type")
        content = clean_text(msg.get("content"))
        if not content:
            continue
        if msg_type == "human":
            role = "user"
        elif msg_type == "ai":
            role = "assistant"
        else:
            continue
        messages.append({"role": role, "content": content})
    return messages


def query_and_solution(record: dict[str, Any]) -> tuple[str, str]:
    query = clean_text(record.get("query"))
    messages = conversation_messages(record)
    if not query:
        for msg in messages:
            if msg["role"] == "user":
                query = msg["content"]
                break
    solution = ""
    for msg in reversed(messages):
        if msg["role"] != "assistant":
            continue
        solution = extract_solution(msg["content"])
        if solution:
            break
    if not solution:
        answer = record.get("answer")
        if isinstance(answer, list):
            solution = clean_text(answer[-1] if answer else "")
        else:
            solution = clean_text(answer)
    return query, solution


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean_rows = load_jsonl(args.audit_dir / "clean_trace_candidates.jsonl")
    rejected_rows = load_jsonl(args.audit_dir / "rejected_trace_candidates.jsonl")

    trace_sft = []
    solution_sft = []

    for wrapped in clean_rows:
        record = wrapped.get("record") or {}
        messages = conversation_messages(record)
        if len(messages) >= 2:
            trace_sft.append(
                {
                    "schema": "upstream_a1_deepseek_teacher_trace",
                    "source": "upstream_a1_trace_pilot",
                    "task_id": record.get("task_id"),
                    "messages": messages,
                }
            )

    for wrapped in rejected_rows:
        reasons = set(wrapped.get("reasons") or [])
        if reasons != {"missing_observation_like_keys"}:
            continue
        record = wrapped.get("record") or {}
        query, solution = query_and_solution(record)
        if query and solution:
            solution_sft.append(
                {
                    "schema": "upstream_a1_deepseek_teacher_solution_only",
                    "source": "upstream_a1_trace_pilot",
                    "task_id": record.get("task_id"),
                    "messages": [
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": solution},
                    ],
                }
            )

    trace_path = args.output_dir / "clean_trace_sft.jsonl"
    solution_path = args.output_dir / "solution_only_sft.jsonl"
    summary_path = args.output_dir / "summary.json"

    with trace_path.open("w", encoding="utf-8") as f:
        for row in trace_sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with solution_path.open("w", encoding="utf-8") as f:
        for row in solution_sft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "clean_trace_sft_records": len(trace_sft),
        "solution_only_sft_records": len(solution_sft),
        "clean_trace_sft_path": str(trace_path),
        "solution_only_sft_path": str(solution_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
