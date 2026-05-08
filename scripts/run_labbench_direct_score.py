#!/usr/bin/env python3
"""Fast direct-LLM LabBench scoring with OpenAI-compatible chat completions."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import logging
import os
import re
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_REPO = Path(os.environ.get("BIOAGENTX_ROOT", ".")).resolve()
DEFAULT_ENV_FILE = Path(os.environ.get("BIOAGENTX_ENV_FILE", ".env"))
DEFAULT_LABBENCH_DATA = Path(
    os.environ.get("LABBENCH_DATA_DIR", str(DEFAULT_REPO / "data/biomni_data/benchmark"))
)


@dataclass
class Config:
    repo: Path
    labbench_data_dir: Path
    output_dir: Path
    dataset: str
    model: str
    base_url: str
    api_key: str
    env_file: Path
    limit: int | None
    offset: int
    workers: int
    timeout_seconds: int
    max_retries: int
    temperature: float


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
    patterns = [
        r"\[ANSWER\]\s*([A-Z])\s*\[/ANSWER\]",
        r"<solution>\s*([A-Z])\s*</solution>",
        r"<answer>\s*([A-Z])\s*</answer>",
    ]
    for pattern in patterns:
        match = re.search(pattern, text or "", flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).upper()
    match = re.search(r"\b([A-Z])\b", text or "", flags=re.IGNORECASE)
    return match.group(1).upper() if match else ""


def summarize(records: list[dict[str, Any]], config: Config) -> dict[str, Any]:
    scored = [r for r in records if isinstance(r.get("score"), (int, float))]
    return {
        "benchmark": "LabBench",
        "mode": "direct_llm",
        "dataset": config.dataset,
        "model": config.model,
        "records": len(records),
        "scored_records": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "errors": sum(1 for r in records if r.get("error")),
        "workers": config.workers,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def chat_completion(config: Config, prompt: str) -> str:
    url = config.base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": config.model,
        "temperature": config.temperature,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a biomedical benchmark solver. Answer multiple-choice biology questions "
                    "with exactly one option letter inside [ANSWER] and [/ANSWER]. Do not explain."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return str(payload["choices"][0]["message"]["content"])


def run_one(config: Config, item: dict[str, Any]) -> dict[str, Any]:
    start = time.time()
    error = None
    final_answer = ""
    for attempt in range(config.max_retries + 1):
        try:
            final_answer = chat_completion(config, item["prompt"])
            break
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            error = {
                "attempt": attempt,
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            if attempt >= config.max_retries:
                break
            time.sleep(min(2**attempt, 8))

    parsed = extract_letter(final_answer)
    expected = str(item["answer"]).strip().upper()
    score = None if error and not final_answer else (1.0 if parsed == expected else 0.0)
    return {
        "record_id": f"labbench:{config.dataset}:{item['index']}",
        "dataset": config.dataset,
        "index": item["index"],
        "prompt": item["prompt"],
        "expected_answer": expected,
        "parsed_answer": parsed,
        "score": score,
        "final_answer": final_answer,
        "error": error,
        "duration_seconds": round(time.time() - start, 3),
    }


def load_items(config: Config) -> list[dict[str, Any]]:
    from biomni.task.lab_bench import lab_bench

    bench = lab_bench(path=str(config.labbench_data_dir), dataset=config.dataset)
    total = len(bench.query)
    indices = list(range(config.offset, total))
    if config.limit is not None:
        indices = indices[: config.limit]
    items = []
    for index in indices:
        example = bench.get_example(index)
        prompt = (
            str(example["prompt"]).rstrip()
            + "\n\nReturn only one option letter in this exact format: [ANSWER]X[/ANSWER]"
        )
        items.append({"index": index, "prompt": prompt, "answer": example["answer"]})
    return items


def run(config: Config) -> list[dict[str, Any]]:
    items = load_items(config)
    records: list[dict[str, Any]] = []
    logging.info("Running %d LabBench %s rows with %d workers", len(items), config.dataset, config.workers)
    with futures.ThreadPoolExecutor(max_workers=config.workers) as executor:
        future_to_item = {executor.submit(run_one, config, item): item for item in items}
        for future in futures.as_completed(future_to_item):
            record = future.result()
            records.append(record)
            records.sort(key=lambda r: int(r["index"]))
            write_json(config.output_dir / f"{config.dataset}_{record['index']}.json", record)
            write_json(config.output_dir / "results.json", records)
            write_json(config.output_dir / "summary.json", summarize(records, config))
            logging.info(
                "Done index=%s score=%s parsed=%s expected=%s",
                record["index"],
                record["score"],
                record["parsed_answer"],
                record["expected_answer"],
            )
    return records


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--labbench-data-dir", type=Path, default=DEFAULT_LABBENCH_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=["CloningScenarios", "DbQA", "FigQA", "LitQA2", "ProtocolQA", "SeqQA", "SuppQA", "TableQA"], default="DbQA")
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=90)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    load_env_file(args.env_file)
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL")
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not base_url:
        raise RuntimeError("OPENAI_BASE_URL or --base-url is required")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY or --api-key is required")

    return Config(
        repo=args.repo.resolve(),
        labbench_data_dir=args.labbench_data_dir,
        output_dir=args.output_dir,
        dataset=args.dataset,
        model=args.model,
        base_url=base_url,
        api_key=api_key,
        env_file=args.env_file,
        limit=args.limit,
        offset=args.offset,
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        temperature=args.temperature,
    )


def main() -> int:
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(config.output_dir)
    os.chdir(config.repo)
    os.environ["PYTHONPATH"] = str(config.repo) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    records = run(config)
    summary = summarize(records, config)
    logging.info("Finished records=%d mean_score=%s errors=%d", summary["records"], summary["mean_score"], summary["errors"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
