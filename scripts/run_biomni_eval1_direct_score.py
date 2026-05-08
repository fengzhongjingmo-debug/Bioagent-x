#!/usr/bin/env python3
"""Fast direct-LLM Biomni-Eval1 scoring with OpenAI-compatible chat completions."""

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

import pandas as pd

from run_biomni_eval1_score import exact_eval1_score, load_manifest_instances


DEFAULT_REPO = Path(os.environ.get("BIOAGENTX_ROOT", ".")).resolve()
DEFAULT_ENV_FILE = Path(os.environ.get("BIOAGENTX_ENV_FILE", ".env"))
DEFAULT_PARQUET = DEFAULT_REPO / "data/biomni_eval1_dataset.parquet"


@dataclass
class Config:
    repo: Path
    input_parquet: Path
    tasks_file: Path | None
    output_dir: Path
    model: str
    base_url: str
    api_key: str
    env_file: Path
    task_names: list[str] | None
    split: str | None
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


def extract_answer(text: str, task_name: str) -> str:
    if not text:
        return ""
    if task_name in {"crispr_delivery", "hle"} or task_name.startswith("lab_bench"):
        patterns = [
            r"\[ANSWER\]\s*([A-Za-z])\s*\[/ANSWER\]",
            r"<solution>\s*([A-Za-z])\s*</solution>",
            r"<answer>\s*([A-Za-z])\s*</answer>",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip().upper()
        stripped = re.sub(r"<[^>]+>", " ", text)
        match = re.search(r"\b([A-Fa-f])\b", stripped)
        return match.group(1).strip().upper() if match else text.strip()

    solution = re.search(r"<solution>(.*?)</solution>", text, flags=re.IGNORECASE | re.DOTALL)
    if solution:
        return solution.group(1).strip()
    answer = re.search(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.IGNORECASE | re.DOTALL)
    if answer:
        return answer.group(1).strip()
    return text.strip()


def load_dataframe(config: Config) -> pd.DataFrame:
    df = pd.read_parquet(config.input_parquet)
    if config.tasks_file:
        instances = load_manifest_instances(config.tasks_file)
        wanted = pd.DataFrame(instances, columns=["task_name", "task_instance_id"])
        wanted["__manifest_order"] = range(len(wanted))
        df = df.merge(wanted, on=["task_name", "task_instance_id"], how="inner")
        missing = set(instances) - set(zip(df["task_name"], df["task_instance_id"].astype(int)))
        if missing:
            preview = sorted(missing)[:5]
            raise ValueError(f"{len(missing)} manifest Eval1 instances not found in parquet, examples={preview}")
        df = df.sort_values("__manifest_order").drop(columns=["__manifest_order"]).reset_index(drop=True)
    if config.task_names:
        df = df[df["task_name"].isin(config.task_names)].copy()
    if config.split and "split" in df.columns:
        df = df[df["split"] == config.split].copy()
    if not config.tasks_file:
        df = df.sort_values(["task_name", "task_instance_id"]).reset_index(drop=True)
    if config.offset:
        df = df.iloc[config.offset :].reset_index(drop=True)
    if config.limit is not None:
        df = df.head(config.limit).reset_index(drop=True)
    return df


def prompt_for_row(row: pd.Series) -> str:
    guard = """
Return only the final benchmark answer in <solution>...</solution>.
For multiple-choice tasks, put only the option letter inside <solution>.
For gene/variant tasks, put only the exact gene symbol or variant string.
For JSON tasks, put only the required JSON object.
Do not explain.
""".strip()
    return str(row["prompt"]).rstrip() + "\n\n" + guard


def chat_completion(config: Config, prompt: str) -> str:
    url = config.base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": config.model,
        "temperature": config.temperature,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a biomedical benchmark solver. Return the shortest valid final answer "
                    "in <solution>...</solution>. Do not use tools. Do not explain."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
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

    parsed = extract_answer(final_answer, item["task_name"])
    score = None if error and not final_answer else exact_eval1_score(item["task_name"], parsed, item["answer"])
    return {
        "record_id": f"eval1_direct:{item['task_name']}:{item['task_instance_id']}",
        "task_name": item["task_name"],
        "task_instance_id": item["task_instance_id"],
        "global_instance_id": item.get("instance_id"),
        "split": item.get("split", ""),
        "prompt": item["raw_prompt"],
        "expected_answer": str(item["answer"]),
        "parsed_answer": parsed,
        "score": score,
        "final_answer": final_answer,
        "error": error,
        "duration_seconds": round(time.time() - start, 3),
    }


def summarize(records: list[dict[str, Any]], config: Config) -> dict[str, Any]:
    scored = [r for r in records if isinstance(r.get("score"), (int, float))]
    by_task: dict[str, list[float]] = {}
    for record in scored:
        by_task.setdefault(record["task_name"], []).append(float(record["score"]))
    return {
        "benchmark": "Biomni-Eval1",
        "mode": "direct_llm",
        "model": config.model,
        "tasks_file": str(config.tasks_file) if config.tasks_file else None,
        "records": len(records),
        "scored_records": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "errors": sum(1 for r in records if r.get("error")),
        "workers": config.workers,
        "by_task": {name: sum(values) / len(values) for name, values in sorted(by_task.items())},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def load_items(config: Config) -> list[dict[str, Any]]:
    df = load_dataframe(config)
    items: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        items.append(
            {
                "task_name": str(row["task_name"]),
                "task_instance_id": int(row["task_instance_id"]),
                "instance_id": int(row["instance_id"]) if "instance_id" in row else None,
                "split": str(row.get("split", "")),
                "raw_prompt": str(row["prompt"]),
                "prompt": prompt_for_row(row),
                "answer": row["answer"],
            }
        )
    return items


def run(config: Config) -> list[dict[str, Any]]:
    items = load_items(config)
    records: list[dict[str, Any]] = []
    logging.info("Running %d direct Eval1 rows with %d workers", len(items), config.workers)
    with futures.ThreadPoolExecutor(max_workers=config.workers) as executor:
        future_to_item = {executor.submit(run_one, config, item): item for item in items}
        for future in futures.as_completed(future_to_item):
            record = future.result()
            records.append(record)
            records.sort(key=lambda r: (str(r["task_name"]), int(r["task_instance_id"])))
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{record['task_name']}_{record['task_instance_id']}")
            write_json(config.output_dir / f"{safe_id}.json", record)
            write_json(config.output_dir / "results.json", records)
            write_json(config.output_dir / "summary.json", summarize(records, config))
            logging.info(
                "Done task=%s id=%s score=%s parsed=%s expected=%s",
                record["task_name"],
                record["task_instance_id"],
                record["score"],
                record["parsed_answer"],
                record["expected_answer"],
            )
    return records


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--input-parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--tasks-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--task-names", nargs="+", default=None)
    parser.add_argument("--split", default=None)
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
        input_parquet=args.input_parquet,
        tasks_file=args.tasks_file,
        output_dir=args.output_dir,
        model=args.model,
        base_url=base_url,
        api_key=api_key,
        env_file=args.env_file,
        task_names=args.task_names,
        split=args.split,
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
