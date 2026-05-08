#!/usr/bin/env python3
"""Filter old Biomni/A1 result files for high-quality teacher trajectories.

This script is intentionally conservative. It keeps only records that look like
successful A1 trajectories: score == 1, no explicit error flags, no observation
errors, and no obvious tool/runtime failure strings inside the trajectory text.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


BAD_TEXT_PATTERNS = [
    r"traceback\s*\(",
    r"traceback \(most recent call last\)",
    r"\bexception\b",
    r"\berror\b",
    r"\bfailed\b",
    r"\btimeout\b",
    r"tool call failed",
    r"observation_errors?\s*[:=]\s*true",
    r"no such file or directory",
    r"permission denied",
    r"api[_ -]?error",
    r"rate limit",
]

ERROR_KEY_RE = re.compile(r"(error|exception|traceback|failed|failure)", re.I)
OBS_ERROR_KEY_RE = re.compile(r"observation.*error|tool.*error", re.I)
TRAJ_KEY_RE = re.compile(
    r"(trajectory|messages|conversation|steps|intermediate|agent|trace|history)",
    re.I,
)


def load_jsonish(path: Path) -> list[Any]:
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("results", "records", "data", "samples", "items", "examples"):
            val = obj.get(key)
            if isinstance(val, list):
                return val
        return [obj]
    return []


def iter_result_files(inputs: list[Path]) -> Iterable[Path]:
    names = {"results.json", "records.json", "trajectories.json", "results.jsonl"}
    for base in inputs:
        if base.is_file():
            yield base
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if path.name in names or path.suffix == ".jsonl":
                yield path


def get_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def find_first(obj: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        val = get_path(obj, name)
        if val is not None:
            return val
    return None


def as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "y"}
    if isinstance(val, (list, tuple, dict)):
        return len(val) > 0
    return False


def walk(obj: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(obj, dict):
        for key, val in obj.items():
            new_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield new_prefix, val
            yield from walk(val, new_prefix)
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            new_prefix = f"{prefix}[{idx}]"
            yield new_prefix, val
            yield from walk(val, new_prefix)


def compact_text(obj: Any, max_chars: int = 200_000) -> str:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    if len(text) > max_chars:
        return text[:max_chars]
    return text


def extract_trajectory(record: dict[str, Any]) -> Any:
    for key, val in walk(record):
        if TRAJ_KEY_RE.search(key) and isinstance(val, (list, dict)):
            return val
    return None


def classify(record: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    score = as_float(
        find_first(
            record,
            (
                "score",
                "final_score",
                "eval_score",
                "result.score",
                "metrics.score",
                "grade",
            ),
        )
    )
    if score is None:
        reasons.append("missing_score")
    elif score < 1.0:
        reasons.append("score_lt_1")

    for key, val in walk(record):
        if OBS_ERROR_KEY_RE.search(key) and truthy(val):
            reasons.append("observation_or_tool_error_flag")
            break

    for key, val in walk(record):
        if ERROR_KEY_RE.search(key) and truthy(val):
            # Keep parsed answer fields such as expected/error-free text from
            # triggering too broadly by requiring the key itself to be error-ish.
            if key.lower().endswith(("error", "errors", "exception", "traceback")):
                reasons.append("error_flag")
                break

    trajectory = extract_trajectory(record)
    if trajectory is None:
        reasons.append("missing_trajectory")

    text = compact_text(trajectory if trajectory is not None else record).lower()
    for pattern in BAD_TEXT_PATTERNS:
        if re.search(pattern, text, re.I):
            reasons.append(f"bad_text:{pattern}")
            break

    return len(reasons) == 0, sorted(set(reasons))


def record_id(record: dict[str, Any], fallback: str) -> str:
    val = find_first(record, ("id", "task_id", "sample_id", "record_id", "index"))
    return str(val) if val is not None else fallback


def task_name(record: dict[str, Any]) -> str:
    val = find_first(record, ("task", "task_name", "task_type", "benchmark_task", "dataset"))
    return str(val) if val is not None else "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-per-task", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    scanned_files = 0
    scanned_records = 0

    for path in iter_result_files(args.inputs):
        try:
            rows = load_jsonish(path)
        except Exception as exc:  # noqa: BLE001
            rejected.append(
                {
                    "source_file": str(path),
                    "record_id": "FILE",
                    "task": "unknown",
                    "reasons": [f"file_load_error:{type(exc).__name__}"],
                }
            )
            continue

        scanned_files += 1
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            scanned_records += 1
            rid = record_id(row, str(idx))
            task = task_name(row)
            dedupe_key = (str(path), task, rid)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            ok, reasons = classify(row)
            wrapped = {
                "source_file": str(path),
                "record_id": rid,
                "task": task,
                "record": row,
            }
            if ok:
                kept.append(wrapped)
            else:
                rejected.append(
                    {
                        "source_file": str(path),
                        "record_id": rid,
                        "task": task,
                        "reasons": reasons,
                    }
                )

    if args.min_per_task > 0:
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in kept:
            by_task[row["task"]].append(row)
        kept = [
            row
            for task in sorted(by_task)
            for row in by_task[task][: args.min_per_task]
        ]

    kept_path = args.output_dir / "teacher_trajectories_high_quality.jsonl"
    rejected_path = args.output_dir / "teacher_trajectories_rejected.jsonl"
    summary_path = args.output_dir / "summary.json"

    with kept_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with rejected_path.open("w", encoding="utf-8") as f:
        for row in rejected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    reason_counts = Counter(
        reason for row in rejected for reason in row.get("reasons", ["unknown"])
    )
    kept_by_task = Counter(row["task"] for row in kept)
    rejected_by_task = Counter(row["task"] for row in rejected)
    summary = {
        "scanned_files": scanned_files,
        "scanned_records": scanned_records,
        "kept_records": len(kept),
        "rejected_records": len(rejected),
        "kept_path": str(kept_path),
        "rejected_path": str(rejected_path),
        "kept_by_task": dict(sorted(kept_by_task.items())),
        "rejected_by_task": dict(sorted(rejected_by_task.items())),
        "reject_reasons": dict(reason_counts.most_common()),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
