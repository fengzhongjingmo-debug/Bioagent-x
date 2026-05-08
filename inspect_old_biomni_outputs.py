#!/usr/bin/env python3
"""Inspect old Biomni output files for scores, answers, and trajectories."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def load_jsonish(path: Path) -> list[Any]:
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("results", "records", "data", "samples", "items", "examples"):
            if isinstance(obj.get(key), list):
                return obj[key]
        return [obj]
    return []


def iter_json_files(inputs: list[Path]) -> Iterable[Path]:
    for base in inputs:
        if base.is_file():
            yield base
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".jsonl"}:
                yield path


def walk(obj: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(obj, dict):
        for key, val in obj.items():
            new_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield new_prefix, val
            yield from walk(val, new_prefix)
    elif isinstance(obj, list):
        for idx, val in enumerate(obj[:3]):
            new_prefix = f"{prefix}[{idx}]"
            yield new_prefix, val
            yield from walk(val, new_prefix)


def preview(val: Any, limit: int = 180) -> str:
    if isinstance(val, (dict, list)):
        text = json.dumps(val, ensure_ascii=False)
    else:
        text = str(val)
    text = " ".join(text.split())
    return text[:limit] + ("..." if len(text) > limit else "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--max-files", type=int, default=20)
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args()

    files = list(iter_json_files(args.inputs))[: args.max_files]
    print(f"JSON files inspected: {len(files)}")

    for path in files:
        try:
            rows = load_jsonish(path)
        except Exception as exc:  # noqa: BLE001
            print(f"\nFILE {path}\n  load_error={type(exc).__name__}: {exc}")
            continue

        dict_rows = [row for row in rows if isinstance(row, dict)]
        if not dict_rows:
            print(f"\nFILE {path}\n  records={len(rows)} no dict records")
            continue

        tasks = Counter(
            str(row.get("task") or row.get("task_name") or row.get("dataset") or "unknown")
            for row in dict_rows
        )
        top_keys = Counter(key for row in dict_rows for key in row.keys())
        nested_keys = Counter(
            key
            for row in dict_rows[: min(20, len(dict_rows))]
            for key, _ in walk(row)
        )
        score_like = [
            key
            for key in nested_keys
            if any(token in key.lower() for token in ("score", "correct", "grade", "pass"))
        ]
        traj_like = [
            key
            for key in nested_keys
            if any(
                token in key.lower()
                for token in (
                    "trajectory",
                    "message",
                    "conversation",
                    "step",
                    "trace",
                    "history",
                    "intermediate",
                    "observation",
                    "tool",
                )
            )
        ]

        print(f"\nFILE {path}")
        print(f"  records={len(dict_rows)}")
        print(f"  tasks={dict(tasks.most_common(8))}")
        print(f"  top_keys={list(top_keys.keys())[:40]}")
        print(f"  score_like_keys={score_like[:40]}")
        print(f"  trajectory_like_keys={traj_like[:60]}")

        for idx, row in enumerate(dict_rows[: args.samples]):
            print(f"  sample[{idx}]")
            for key in list(row.keys())[:30]:
                print(f"    {key}: {preview(row[key])}")


if __name__ == "__main__":
    main()
