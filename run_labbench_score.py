#!/usr/bin/env python3
"""Run LabBench score-only evaluation with one reusable A1 agent."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_REPO = Path("$BIOAGENTX_ROOT")
DEFAULT_ENV_FILE = Path("$BIOMNI_UPSTREAM_ROOT/.env")
DEFAULT_LABBENCH_DATA = Path("$BIOMNI_UPSTREAM_ROOT/data/biomni_data/benchmark")


@dataclass
class Config:
    repo: Path
    labbench_data_dir: Path
    output_dir: Path
    dataset: str
    model: str
    source: str
    base_url: str | None
    api_key: str | None
    env_file: Path
    data_dir: Path
    use_tool_retriever: bool
    answer_only: bool
    limit: int | None
    offset: int
    timeout_seconds: int
    continue_on_error: bool
    sleep_seconds: float


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output_dir / "runner.log", encoding="utf-8")],
    )


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_letter(text: str) -> str:
    if not text:
        return ""
    patterns = [
        r"\[ANSWER\]\s*([A-Z])\s*\[/ANSWER\]",
        r"<solution>\s*([A-Z])\s*</solution>",
        r"<answer>\s*([A-Z])\s*</answer>",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).upper()
    stripped = re.sub(r"<[^>]+>", " ", text)
    match = re.search(r"\b([A-Z])\b", stripped, flags=re.IGNORECASE)
    return match.group(1).upper() if match else text.strip()


def build_prompt(prompt: str, answer_only: bool) -> str:
    if not answer_only:
        return prompt
    guard = """

Benchmark scoring instruction:
- Do not call tools or execute code.
- Return only the final answer as [ANSWER]X[/ANSWER], where X is one option letter.
- Do not include explanation.
""".strip()
    return prompt.rstrip() + "\n\n" + guard


def instantiate_agent(config: Config):
    from biomni.agent import A1

    base_url = config.base_url or os.getenv("OPENAI_BASE_URL")
    api_key = config.api_key or os.getenv("OPENAI_API_KEY") or "EMPTY"
    if config.source == "Custom" and not base_url:
        raise RuntimeError("OPENAI_BASE_URL or --base-url is required for source='Custom'")

    return A1(
        path=str(config.data_dir),
        llm=config.model,
        source=config.source,
        base_url=base_url,
        api_key=api_key,
        use_tool_retriever=config.use_tool_retriever,
        expected_data_lake_files=[],
        timeout_seconds=config.timeout_seconds,
    )


def summarize(records: list[dict[str, Any]], config: Config) -> dict[str, Any]:
    scored = [r for r in records if isinstance(r.get("score"), (int, float))]
    return {
        "benchmark": "LabBench",
        "dataset": config.dataset,
        "model": config.model,
        "source": config.source,
        "records": len(records),
        "scored_records": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "errors": sum(1 for r in records if r.get("error")),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def run(config: Config) -> list[dict[str, Any]]:
    from biomni.task.lab_bench import lab_bench

    bench = lab_bench(path=str(config.labbench_data_dir), dataset=config.dataset)
    total = len(bench.query)
    indices = list(range(config.offset, total))
    if config.limit is not None:
        indices = indices[: config.limit]
    logging.info("Loaded LabBench %s with %d total rows; running %d rows", config.dataset, total, len(indices))

    agent = instantiate_agent(config)
    records: list[dict[str, Any]] = []
    for ordinal, index in enumerate(indices, start=1):
        start = time.time()
        example = bench.get_example(index)
        prompt = build_prompt(str(example["prompt"]), config.answer_only)
        expected = str(example["answer"]).strip().upper()
        logging.info("Running %d/%d dataset=%s index=%d", ordinal, len(indices), config.dataset, index)

        error = None
        log_items: list[str] = []
        final_answer = ""
        parsed_answer = ""
        score = None
        try:
            log_items, final_answer = agent.go(prompt)
            parsed_answer = extract_letter(str(final_answer))
            score = 1.0 if parsed_answer.upper() == expected else 0.0
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
            logging.exception("Failed LabBench dataset=%s index=%d", config.dataset, index)
            if not config.continue_on_error:
                raise

        record = {
            "record_id": f"labbench:{config.dataset}:{index}",
            "dataset": config.dataset,
            "index": index,
            "prompt": example["prompt"],
            "expected_answer": expected,
            "parsed_answer": parsed_answer,
            "score": score,
            "final_answer": final_answer,
            "log": log_items,
            "error": error,
            "duration_seconds": round(time.time() - start, 3),
        }
        records.append(record)
        write_json(config.output_dir / f"{config.dataset}_{index}.json", record)
        write_json(config.output_dir / "results.json", records)
        write_json(config.output_dir / "summary.json", summarize(records, config))
        if config.sleep_seconds:
            time.sleep(config.sleep_seconds)

    return records


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--labbench-data-dir", type=Path, default=DEFAULT_LABBENCH_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=["DbQA", "SeqQA"], default="DbQA")
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--source", default="Custom")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_REPO / "data")
    parser.add_argument("--use-tool-retriever", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--answer-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    args = parser.parse_args()

    return Config(
        repo=args.repo.resolve(),
        labbench_data_dir=args.labbench_data_dir,
        output_dir=args.output_dir,
        dataset=args.dataset,
        model=args.model,
        source=args.source,
        base_url=args.base_url,
        api_key=args.api_key,
        env_file=args.env_file,
        data_dir=args.data_dir,
        use_tool_retriever=args.use_tool_retriever,
        answer_only=args.answer_only,
        limit=args.limit,
        offset=args.offset,
        timeout_seconds=args.timeout_seconds,
        continue_on_error=args.continue_on_error,
        sleep_seconds=args.sleep_seconds,
    )


def main() -> int:
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(config.output_dir)
    os.chdir(config.repo)
    os.environ["PYTHONPATH"] = str(config.repo) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    load_env_file(config.env_file)
    records = run(config)
    summary = summarize(records, config)
    logging.info("Finished records=%d mean_score=%s errors=%d", summary["records"], summary["mean_score"], summary["errors"])
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
