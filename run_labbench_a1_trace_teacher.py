#!/usr/bin/env python3
"""Run LAB-Bench examples through upstream Biomni A1 and save trace-like attrs."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any

from run_upstream_a1_trace_pilot import collect_trace_like_attrs, jsonable, supported_kwargs


LAB_BENCH_DATASETS = [
    "CloningScenarios",
    "DbQA",
    "FigQA",
    "LitQA2",
    "ProtocolQA",
    "SeqQA",
    "SuppQA",
    "TableQA",
]

ANSWER_RE = re.compile(r"\[ANSWER\]\s*([A-Z])\s*\[/ANSWER\]", re.IGNORECASE)
SOLUTION_RE = re.compile(
    r"<solution>\s*(?:\[ANSWER\]\s*)?([A-Z])(?:\s*\[/ANSWER\])?\s*</solution>",
    re.IGNORECASE,
)
FALLBACK_RE = re.compile(r"(?:^|\b)([A-Z])(?:\b|$)")


def parse_answer(text: Any, valid_choices: set[str]) -> str | None:
    if text is None:
        return None
    value = str(text)
    match = ANSWER_RE.search(value)
    if match:
        choice = match.group(1).upper()
        return choice if choice in valid_choices else None
    match = SOLUTION_RE.search(value)
    if match:
        choice = match.group(1).upper()
        return choice if choice in valid_choices else None
    candidates = [m.group(1).upper() for m in FALLBACK_RE.finditer(value)]
    candidates = [choice for choice in candidates if choice in valid_choices]
    return candidates[-1] if candidates else None


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_completed(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("task_id"):
                done.add(str(row["task_id"]))
    return done


def summarize(records_path: Path) -> dict[str, Any]:
    rows = []
    if records_path.exists():
        with records_path.open("r", encoding="utf-8", errors="replace") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    scored = [row for row in rows if row.get("prediction_for_metrics") is not None]
    return {
        "records": len(rows),
        "errors": sum(1 for row in rows if row.get("error")),
        "scored_records": len(scored),
        "accuracy": (sum(1 for row in scored if row.get("correct")) / len(scored))
        if scored
        else 0.0,
        "records_path": str(records_path),
    }


def configure_env(model: str, source: str, base_url: str | None, api_key: str | None) -> None:
    os.environ["BIOMNI_LLM"] = model
    os.environ["BIOMNI_LLM_MODEL"] = model
    os.environ["BIOMNI_SOURCE"] = source
    if base_url:
        os.environ["CUSTOM_MODEL_BASE_URL"] = base_url
        os.environ["BIOMNI_CUSTOM_BASE_URL"] = base_url
    if api_key:
        os.environ["CUSTOM_MODEL_API_KEY"] = api_key
        os.environ["BIOMNI_CUSTOM_API_KEY"] = api_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="./data")
    parser.add_argument("--benchmark-data-path", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=["DbQA"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", default="Custom")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-pdf", action="store_true")
    args = parser.parse_args()

    datasets = LAB_BENCH_DATASETS if "all" in args.datasets else args.datasets
    invalid = [d for d in datasets if d not in LAB_BENCH_DATASETS]
    if invalid:
        raise ValueError(f"Unknown datasets: {invalid}")

    benchmark_data_path = args.benchmark_data_path or args.data_path
    configure_env(args.model, args.source, args.base_url, args.api_key)

    from biomni.agent import A1
    from biomni.config import default_config
    from biomni.task.lab_bench import lab_bench

    default_config.llm = args.model
    default_config.source = args.source
    default_config.base_url = args.base_url
    default_config.api_key = args.api_key
    default_config.timeout_seconds = args.timeout_seconds
    default_config.path = args.data_path

    agent_kwargs = {
        "path": args.data_path,
        "llm": args.model,
        "source": args.source,
        "base_url": args.base_url,
        "api_key": args.api_key,
        "timeout_seconds": args.timeout_seconds,
        "expected_data_lake_files": [],
    }
    agent = A1(**supported_kwargs(A1, agent_kwargs))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    completed = read_completed(records_path) if args.resume else set()

    for dataset in datasets:
        try:
            task = lab_bench(path=benchmark_data_path, dataset=dataset, seed=args.seed)
        except TypeError:
            task = lab_bench(path=benchmark_data_path, dataset=dataset)
        examples = list(task.get_iterator())[args.start :]
        if args.limit is not None:
            examples = examples[: args.limit]

        for offset, example in enumerate(examples, start=args.start):
            task_id = f"labbench_{dataset}_{offset}_{example['id']}"
            if task_id in completed:
                print(f"[{dataset}] skip completed {task_id}", flush=True)
                continue
            valid_choices = {
                chr(ord("A") + i) for i in range(len(task.df.iloc[offset]["options"]))
            }
            started = time.time()
            record: dict[str, Any] = {
                "task_id": task_id,
                "benchmark": "LAB-Bench",
                "dataset": dataset,
                "index": offset,
                "id": example["id"],
                "subtask": example.get("subtask"),
                "query": example["prompt"],
                "answer": example["answer"],
                "refrain_label": example["refrain_label"],
                "model": args.model,
                "source": args.source,
                "base_url": args.base_url,
                "benchmark_data_path": benchmark_data_path,
            }
            try:
                answer = agent.go(example["prompt"])
                record["raw_answer"] = jsonable(answer)
                response_text = answer[-1] if isinstance(answer, list) and answer else answer
                if isinstance(response_text, list) and response_text:
                    response_text = response_text[-1]
                record["raw_response"] = str(response_text)
                prediction = parse_answer(record["raw_response"], valid_choices)
                record["prediction"] = prediction
                record["prediction_for_metrics"] = prediction or example["refrain_label"]
                record["correct"] = record["prediction_for_metrics"] == example["answer"]
                record["refrained"] = (
                    record["prediction_for_metrics"] == example["refrain_label"]
                )
                record["trace_like_attrs"] = collect_trace_like_attrs(agent)
                record["error"] = None
                if args.save_pdf:
                    pdf_path = args.output_dir / f"{task_id}.pdf"
                    try:
                        agent.save_conversation_history(str(pdf_path))
                        record["pdf_path"] = str(pdf_path)
                    except Exception as exc:  # noqa: BLE001
                        record["pdf_error"] = f"{type(exc).__name__}: {exc}"
            except Exception as exc:  # noqa: BLE001
                record["raw_answer"] = None
                record["raw_response"] = None
                record["prediction"] = None
                record["prediction_for_metrics"] = example["refrain_label"]
                record["correct"] = record["prediction_for_metrics"] == example["answer"]
                record["refrained"] = True
                record["trace_like_attrs"] = {}
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["traceback"] = traceback.format_exc()

            record["elapsed_seconds"] = round(time.time() - started, 3)
            append_jsonl(records_path, record)
            print(
                f"[{dataset}] {offset + 1}/{len(task.df)} id={example['id']} "
                f"correct={record.get('correct')} error={record.get('error')}",
                flush=True,
            )

    summary = summarize(records_path)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
