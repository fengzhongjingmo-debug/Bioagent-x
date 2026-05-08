#!/usr/bin/env python3
"""Compare two Biomni benchmark trajectory result files."""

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
    raise ValueError(f"Unsupported results payload: {path}")


def mean_score(records: list[dict[str, Any]]) -> float | None:
    scores = [float(r["score"]) for r in records if isinstance(r.get("score"), (int, float))]
    return sum(scores) / len(scores) if scores else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--after-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = read_records(args.baseline_results)
    after = read_records(args.after_results)
    baseline_by_id = {r.get("task_id"): r for r in baseline}
    after_by_id = {r.get("task_id"): r for r in after}
    common_ids = sorted(set(baseline_by_id) & set(after_by_id))

    pairs = []
    improved = regressed = tied = scored_pairs = 0
    for task_id in common_ids:
        before = baseline_by_id[task_id]
        new = after_by_id[task_id]
        before_score = before.get("score")
        after_score = new.get("score")
        delta = None
        if isinstance(before_score, (int, float)) and isinstance(after_score, (int, float)):
            scored_pairs += 1
            delta = float(after_score) - float(before_score)
            if delta > 0:
                improved += 1
            elif delta < 0:
                regressed += 1
            else:
                tied += 1
        pairs.append(
            {
                "task_id": task_id,
                "benchmark": new.get("benchmark") or before.get("benchmark"),
                "baseline_score": before_score,
                "after_score": after_score,
                "delta": delta,
                "baseline_answer": before.get("parsed_answer"),
                "after_answer": new.get("parsed_answer"),
            }
        )

    report = {
        "baseline_results": str(args.baseline_results),
        "after_results": str(args.after_results),
        "baseline_mean_score": mean_score(baseline),
        "after_mean_score": mean_score(after),
        "common_tasks": len(common_ids),
        "scored_pairs": scored_pairs,
        "improved": improved,
        "regressed": regressed,
        "tied": tied,
        "pairs": pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
