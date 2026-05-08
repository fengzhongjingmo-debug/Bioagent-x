#!/usr/bin/env python3
"""Launch score-only benchmark shards concurrently."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_REPO = Path("$BIOAGENTX_ROOT")
DEFAULT_PYTHON = Path("python")


@dataclass
class Shard:
    offset: int
    limit: int
    output_dir: Path
    command: list[str]


def read_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "records" in payload:
        return payload["records"]
    raise ValueError(f"Unsupported results payload: {path}")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if isinstance(r.get("score"), (int, float))]
    by_key: dict[str, list[float]] = {}
    for record in scored:
        key = str(record.get("task_name") or record.get("dataset") or "unknown")
        by_key.setdefault(key, []).append(float(record["score"]))
    return {
        "records": len(rows),
        "scored_records": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "errors": sum(1 for r in rows if r.get("error")),
        "by_group": {key: sum(values) / len(values) for key, values in sorted(by_key.items())},
        "counts_by_group": {key: len(values) for key, values in sorted(by_key.items())},
    }


def build_shards(args: argparse.Namespace) -> list[Shard]:
    shards: list[Shard] = []
    remaining = args.total_limit
    offset = args.offset
    shard_index = 0
    while remaining is None or remaining > 0:
        limit = args.shard_size if remaining is None else min(args.shard_size, remaining)
        shard_dir = args.output_root / f"shard_{shard_index:04d}_offset_{offset}_limit_{limit}"
        if args.benchmark == "eval1":
            script = args.repo / "run_biomni_eval1_score.py"
            command = [
                str(args.python),
                str(script),
                "--repo",
                str(args.repo),
                "--input-parquet",
                str(args.input_parquet),
                "--output-dir",
                str(shard_dir),
                "--model",
                args.model,
                "--source",
                args.source,
                "--offset",
                str(offset),
                "--limit",
                str(limit),
                "--timeout-seconds",
                str(args.timeout_seconds),
                "--answer-only",
                "--continue-on-error",
            ]
        else:
            script = args.repo / "run_labbench_score.py"
            command = [
                str(args.python),
                str(script),
                "--repo",
                str(args.repo),
                "--labbench-data-dir",
                str(args.labbench_data_dir),
                "--output-dir",
                str(shard_dir),
                "--dataset",
                args.dataset,
                "--model",
                args.model,
                "--source",
                args.source,
                "--offset",
                str(offset),
                "--limit",
                str(limit),
                "--timeout-seconds",
                str(args.timeout_seconds),
                "--answer-only",
                "--continue-on-error",
            ]

        if args.base_url:
            command.extend(["--base-url", args.base_url])
        if args.api_key:
            command.extend(["--api-key", args.api_key])
        if not args.use_tool_retriever:
            command.append("--no-use-tool-retriever")
        else:
            command.append("--use-tool-retriever")

        shards.append(Shard(offset=offset, limit=limit, output_dir=shard_dir, command=command))
        shard_index += 1
        offset += limit
        if remaining is not None:
            remaining -= limit
            if remaining <= 0:
                break
        if args.max_shards is not None and shard_index >= args.max_shards:
            break
    return shards


def run_shards(args: argparse.Namespace, shards: list[Shard]) -> int:
    args.output_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(args.repo) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    running: list[tuple[Shard, subprocess.Popen[Any]]] = []
    completed: list[dict[str, Any]] = []

    pending = list(shards)
    while pending or running:
        while pending and len(running) < args.jobs:
            shard = pending.pop(0)
            shard.output_dir.mkdir(parents=True, exist_ok=True)
            log_file = open(shard.output_dir / "launcher.log", "w", encoding="utf-8")
            print(f"START offset={shard.offset} limit={shard.limit} -> {shard.output_dir}")
            proc = subprocess.Popen(shard.command, cwd=args.repo, env=env, stdout=log_file, stderr=subprocess.STDOUT)
            running.append((shard, proc))

        still_running: list[tuple[Shard, subprocess.Popen[Any]]] = []
        for shard, proc in running:
            rc = proc.poll()
            if rc is None:
                still_running.append((shard, proc))
                continue
            print(f"DONE offset={shard.offset} limit={shard.limit} rc={rc}")
            completed.append({"offset": shard.offset, "limit": shard.limit, "output_dir": str(shard.output_dir), "returncode": rc})
        running = still_running
        if running or pending:
            time.sleep(args.poll_seconds)

    (args.output_root / "shards.json").write_text(json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all(item["returncode"] == 0 for item in completed) else 1


def merge_outputs(output_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for path in sorted(output_root.glob("shard_*/results.json")):
        rows.extend(read_records(path))
    summary = summarize(rows)
    (output_root / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["eval1", "labbench"], required=True)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--source", default="Custom")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--use-tool-retriever", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--total-limit", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--input-parquet", type=Path, default=DEFAULT_REPO / "data/biomni_eval1_dataset.parquet")
    parser.add_argument("--labbench-data-dir", type=Path, default=Path("$BIOMNI_UPSTREAM_ROOT/data/biomni_data/benchmark"))
    parser.add_argument("--dataset", choices=["DbQA", "SeqQA"], default="DbQA")
    args = parser.parse_args()

    shards = build_shards(args)
    (args.output_root / "planned_shards.json").parent.mkdir(parents=True, exist_ok=True)
    (args.output_root / "planned_shards.json").write_text(
        json.dumps(
            [{"offset": s.offset, "limit": s.limit, "output_dir": str(s.output_dir), "command": s.command} for s in shards],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    rc = run_shards(args, shards)
    summary = merge_outputs(args.output_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
