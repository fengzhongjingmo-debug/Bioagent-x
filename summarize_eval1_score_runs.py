#!/usr/bin/env python3
"""Summarize one or more Biomni-Eval1 score-only result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "records" in payload:
        return payload["records"]
    raise ValueError(f"Unsupported results file: {path}")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if isinstance(r.get("score"), (int, float))]
    by_task: dict[str, list[float]] = {}
    for record in scored:
        by_task.setdefault(str(record.get("task_name", "unknown")), []).append(float(record["score"]))

    return {
        "records": len(rows),
        "scored_records": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "errors": sum(1 for r in rows if r.get("error")),
        "by_task": {name: sum(values) / len(values) for name, values in sorted(by_task.items())},
        "counts_by_task": {name: len(values) for name, values in sorted(by_task.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for path in args.results:
        rows.extend(read_records(path))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = summarize(rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
