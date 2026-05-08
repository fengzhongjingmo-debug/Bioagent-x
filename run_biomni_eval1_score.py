#!/usr/bin/env python3
"""Run Biomni-Eval1 scoring with one reusable A1 agent.

This is the maintained, benchmark-score-oriented counterpart to the legacy
`$BIOMNI_UPSTREAM_ROOT/run_eval1.py` script.  The legacy script was useful because
it initialized BiomniEval1 and A1 once, then looped over the dataframe.  This
version keeps that speed property while adding:

- local parquet support for offline Eval1;
- exact task-specific scoring compatible with BiomniEval1 logic;
- optional legacy substring scoring for comparison with old runs;
- JSON outputs suitable for baseline vs distilled-Qwen comparison.

It is a scorer, not the main distillation trajectory collector.  Use
`run_biomni_distillation_trajectories.py` when you need per-record retrieval
snapshots and logs for SFT data.
"""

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

import pandas as pd


DEFAULT_REPO = Path("$BIOAGENTX_ROOT")
DEFAULT_ENV_FILE = Path("$BIOMNI_UPSTREAM_ROOT/.env")
DEFAULT_PARQUET = DEFAULT_REPO / "data/biomni_eval1_dataset.parquet"


@dataclass
class Config:
    repo: Path
    input_parquet: Path
    tasks_file: Path | None
    output_dir: Path
    model: str
    source: str
    base_url: str | None
    api_key: str | None
    env_file: Path
    data_dir: Path
    use_tool_retriever: bool
    answer_only: bool
    task_names: list[str] | None
    split: str | None
    limit: int | None
    offset: int
    timeout_seconds: int
    continue_on_error: bool
    legacy_contains_score: bool
    sleep_seconds: float


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "runner.log", encoding="utf-8"),
        ],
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

    patterns = [
        r"\[ANSWER\]\s*([A-Za-z])\s*\[/ANSWER\]",
        r"<solution>\s*([A-Za-z])\s*</solution>",
        r"<answer>\s*([A-Za-z])\s*</answer>",
    ]
    if task_name in {"crispr_delivery", "hle"} or task_name.startswith("lab_bench"):
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()
        stripped = re.sub(r"<[^>]+>", " ", text)
        match = re.search(r"\b([A-Fa-f])\b", stripped)
        return match.group(1).strip() if match else text.strip()

    solution = re.search(r"<solution>(.*?)</solution>", text, flags=re.IGNORECASE | re.DOTALL)
    if solution:
        return solution.group(1).strip()
    answer = re.search(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.IGNORECASE | re.DOTALL)
    if answer:
        return answer.group(1).strip()
    return text.strip()


def parse_jsonish(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        import ast

        return ast.literal_eval(value)


def exact_eval1_score(task_name: str, user_answer: str, ground_truth: Any) -> float:
    gt = str(ground_truth)
    pred = user_answer.strip()

    if task_name in {"crispr_delivery", "hle"} or task_name.startswith("lab_bench"):
        return 1.0 if pred.upper() == gt.strip().upper() else 0.0

    if task_name.startswith("gwas_causal_gene") or task_name == "screen_gene_retrieval":
        return 1.0 if pred.upper() == gt.strip().upper() else 0.0

    if task_name == "gwas_variant_prioritization":
        return 1.0 if pred == gt.strip() else 0.0

    if task_name == "rare_disease_diagnosis":
        try:
            user_dict = parse_jsonish(user_answer)
            gt_dict = parse_jsonish(ground_truth)
            return 1.0 if user_dict.get("OMIM_ID") == gt_dict.get("OMIM_ID") else 0.0
        except Exception:
            return 0.0

    if task_name == "patient_gene_detection":
        try:
            user_dict = parse_jsonish(user_answer)
            predicted_genes = user_dict.get("causal_gene", [])
            if not isinstance(predicted_genes, list):
                predicted_genes = [predicted_genes]
            true_genes = [g.strip() for g in gt.split(",")] if "," in gt else [gt]
            return 1.0 if predicted_genes and set(true_genes) & set(predicted_genes) else 0.0
        except Exception:
            return 0.0

    return 1.0 if pred == gt.strip() else 0.0


def legacy_contains_score(raw_output: str, ground_truth: Any) -> float:
    return 1.0 if str(ground_truth).strip().lower() in raw_output.lower() else 0.0


def build_prompt(prompt: str, answer_only: bool) -> str:
    if not answer_only:
        return prompt
    guard = """

Benchmark scoring instruction:
- Do not call tools or execute code.
- Return only the final answer in <solution>...</solution>.
- For multiple-choice tasks, put only the option letter inside <solution>.
- For gene/variant tasks, put only the exact gene symbol or variant string.
- For JSON tasks, put only the required JSON object.
""".strip()
    return prompt.rstrip() + "\n\n" + guard


def load_manifest_instances(path: Path) -> list[tuple[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tasks = payload.get("tasks", payload) if isinstance(payload, dict) else payload
    if not isinstance(tasks, list):
        raise ValueError("--tasks-file must be a list or an object with a 'tasks' list")
    instances: list[tuple[str, int]] = []
    for task in tasks:
        if "task_name" not in task or "task_instance_id" not in task:
            raise ValueError(f"Manifest task is missing task_name/task_instance_id: {task}")
        instances.append((str(task["task_name"]), int(task["task_instance_id"])))
    return instances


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
    legacy_scored = [r for r in records if isinstance(r.get("legacy_contains_score"), (int, float))]
    by_task: dict[str, list[float]] = {}
    for record in scored:
        by_task.setdefault(record["task_name"], []).append(float(record["score"]))
    return {
        "model": config.model,
        "source": config.source,
        "tasks_file": str(config.tasks_file) if config.tasks_file else None,
        "records": len(records),
        "scored_records": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "legacy_mean_score": (
            sum(float(r["legacy_contains_score"]) for r in legacy_scored) / len(legacy_scored)
            if legacy_scored
            else None
        ),
        "errors": sum(1 for r in records if r.get("error")),
        "by_task": {name: sum(values) / len(values) for name, values in sorted(by_task.items())},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def run(config: Config) -> list[dict[str, Any]]:
    df = load_dataframe(config)
    logging.info("Loaded %d Eval1 rows from %s", len(df), config.input_parquet)
    agent = instantiate_agent(config)

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        start = time.time()
        task_name = str(row["task_name"])
        task_instance_id = int(row["task_instance_id"])
        prompt = build_prompt(str(row["prompt"]), config.answer_only)
        ground_truth = row["answer"]
        logging.info("Running %d/%d task=%s id=%s", idx + 1, len(df), task_name, task_instance_id)

        error = None
        log_items: list[str] = []
        final_answer = ""
        parsed_answer = ""
        score = None
        contains_score = None
        try:
            log_items, final_answer = agent.go(prompt)
            parsed_answer = extract_answer(str(final_answer), task_name)
            score = exact_eval1_score(task_name, parsed_answer, ground_truth)
            contains_score = legacy_contains_score(str(final_answer), ground_truth) if config.legacy_contains_score else None
        except Exception as exc:
            error = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            logging.exception("Failed task=%s id=%s", task_name, task_instance_id)
            if not config.continue_on_error:
                raise

        record = {
            "record_id": f"eval1:{task_name}:{task_instance_id}",
            "task_name": task_name,
            "task_instance_id": task_instance_id,
            "global_instance_id": int(row["instance_id"]) if "instance_id" in row else None,
            "split": str(row.get("split", "")),
            "prompt": str(row["prompt"]),
            "expected_answer": str(ground_truth),
            "parsed_answer": parsed_answer,
            "score": score,
            "legacy_contains_score": contains_score,
            "final_answer": final_answer,
            "log": log_items,
            "error": error,
            "duration_seconds": round(time.time() - start, 3),
        }
        records.append(record)
        write_json(config.output_dir / f"{task_name}_{task_instance_id}.json", record)
        write_json(config.output_dir / "results.json", records)
        write_json(config.output_dir / "summary.json", summarize(records, config))
        if config.sleep_seconds:
            time.sleep(config.sleep_seconds)

    return records


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--input-parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--tasks-file", type=Path, default=None, help="Optional Eval1 manifest used to score an exact fixed subset.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--source", default="Custom")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_REPO / "data")
    parser.add_argument("--use-tool-retriever", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--answer-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--task-names", nargs="+", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--legacy-contains-score", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    args = parser.parse_args()

    return Config(
        repo=args.repo.resolve(),
        input_parquet=args.input_parquet,
        tasks_file=args.tasks_file,
        output_dir=args.output_dir,
        model=args.model,
        source=args.source,
        base_url=args.base_url,
        api_key=args.api_key,
        env_file=args.env_file,
        data_dir=args.data_dir,
        use_tool_retriever=args.use_tool_retriever,
        answer_only=args.answer_only,
        task_names=args.task_names,
        split=args.split,
        limit=args.limit,
        offset=args.offset,
        timeout_seconds=args.timeout_seconds,
        continue_on_error=args.continue_on_error,
        legacy_contains_score=args.legacy_contains_score,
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
