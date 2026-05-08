#!/usr/bin/env python3
"""Run Biomni/A1 benchmark trajectories for distillation and score comparison.

This runner is intentionally benchmark-oriented.  It supports the first two
priority sources for the current project:

1. LabBench-style multiple-choice tasks.
2. Biomni-Eval1 tasks.

The same manifest can be run under three comparable conditions:

- baseline_biomni_direct: current Biomni/A1 model, no teacher assumption.
- teacher_deepseek_trajectory: DeepSeek teacher trajectories for distillation.
- distilled_qwen_after_sft: post-SFT local Qwen endpoint for the final A/B score.

OpenClaw content remains non-executable workflow/SOP know-how loaded by Biomni.
BioMCP remains an optional external biomedical evidence tool.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_REPO = Path("$BIOAGENTX_ROOT")
DEFAULT_ENV_FILE = Path("$BIOMNI_UPSTREAM_ROOT/.env")
DEFAULT_BIOMCP_CONFIG = DEFAULT_REPO / "tutorials/examples/add_biomcp_server/biomcp_config.yaml"

CONDITIONS = {
    "baseline_biomni_direct",
    "teacher_deepseek_trajectory",
    "distilled_qwen_after_sft",
    "after_with_openclaw",
    "before_no_openclaw",
    "biomcp_enabled",
}


@dataclass
class RunConfig:
    repo: Path
    tasks_file: Path
    output_dir: Path
    model: str
    source: str
    condition: str
    env_file: Path
    data_dir: Path
    labbench_data_dir: Path | None
    biomni_eval1_parquet: Path | None
    base_url: str | None
    api_key: str | None
    use_tool_retriever: bool
    add_biomcp: bool
    biomcp_config: Path
    no_execute: bool
    limit: int | None
    timeout_seconds: int
    sleep_seconds: float
    max_retries: int
    continue_on_error: bool
    teacher_xml: bool
    dry_run: bool


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "runner.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")],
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


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_id(value: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value)).strip("_")


def extract_answer(text: str, benchmark: str | None = None) -> str:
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
            return match.group(1).strip().upper()

    if benchmark and benchmark.startswith("labbench"):
        match = re.search(r"\b([A-Z])\b", text.strip())
        return match.group(1).upper() if match else text.strip()

    # Biomni-Eval1 tasks may expect a gene symbol, variant string, or JSON.
    solution = re.search(r"<solution>(.*?)</solution>", text, flags=re.IGNORECASE | re.DOTALL)
    if solution:
        return solution.group(1).strip()
    answer = re.search(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.IGNORECASE | re.DOTALL)
    if answer:
        return answer.group(1).strip()
    return text.strip()


def parse_biomcp_calls(log_items: list[str]) -> list[dict[str, str]]:
    calls: list[dict[str, str]] = []
    seen: set[str] = set()
    joined = "\n".join(str(item) for item in log_items)
    patterns = [
        r"biomcp\s*\(\s*command\s*=\s*(['\"])(.*?)\1\s*\)",
        r"biomcp\s*\(\s*(['\"])(.*?)\1\s*\)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, joined, flags=re.DOTALL):
            command = match.group(2).strip()
            if command and command not in seen:
                seen.add(command)
                calls.append({"tool": "biomcp", "command": command})
    return calls


def compact_observations(log_items: list[str], limit: int = 2000) -> list[str]:
    observations: list[str] = []
    for item in log_items:
        text = str(item)
        for match in re.finditer(r"<observation>(.*?)</observation>", text, flags=re.DOTALL | re.IGNORECASE):
            obs = match.group(1).strip()
            if len(obs) > limit:
                obs = obs[:limit] + "\n... [truncated]"
            observations.append(obs)
    return observations


def has_observation_errors(observations: list[str]) -> bool:
    error_markers = [
        "error:",
        "traceback",
        "network is unreachable",
        "failed to establish a new connection",
        "invalid_request_error",
        "set your api_key explicitly",
    ]
    for obs in observations:
        lowered = obs.lower()
        if any(marker in lowered for marker in error_markers):
            return True
    return False


def selected_tool_names(selected: dict[str, Any] | None) -> list[str]:
    if not selected:
        return []
    names = []
    for tool in selected.get("tools", []):
        if isinstance(tool, dict):
            names.append(str(tool.get("name", "")))
        else:
            names.append(str(getattr(tool, "name", tool)))
    return [name for name in names if name]


def selected_know_how_ids(selected: dict[str, Any] | None) -> list[str]:
    if not selected:
        return []
    ids = []
    for doc in selected.get("know_how", []):
        if isinstance(doc, dict):
            ids.append(str(doc.get("id") or doc.get("name") or ""))
        else:
            ids.append(str(doc))
    return [doc_id for doc_id in ids if doc_id]


def selected_libraries(selected: dict[str, Any] | None) -> list[str]:
    if not selected:
        return []
    out = []
    for lib in selected.get("libraries", []):
        if isinstance(lib, dict):
            out.append(str(lib.get("name", "")))
        else:
            out.append(str(lib))
    return [x for x in out if x]


def selected_data_lake(selected: dict[str, Any] | None) -> list[str]:
    if not selected:
        return []
    return [str(x.get("name", "")) if isinstance(x, dict) else str(x) for x in selected.get("data_lake", [])]


def is_openclaw_id(doc_id: str) -> bool:
    text = doc_id.lower()
    return text.startswith("openclaw_") or "/openclaw_" in text or "openclaw" in text


def labels_for_run(
    task: dict[str, Any],
    selected: dict[str, Any] | None,
    answer: str,
    score: float | None,
    observation_errors: bool = False,
) -> dict[str, Any]:
    expected = [str(x) for x in task.get("expected_openclaw_skills", [])]
    selected_ids = selected_know_how_ids(selected)
    missing = [doc_id for doc_id in expected if doc_id not in selected_ids]
    selected_openclaw = [doc_id for doc_id in selected_ids if is_openclaw_id(doc_id)]

    labels = {
        "retrieval_pass": not missing if expected else None,
        "missing_expected_openclaw_skills": missing,
        "tool_use_pass": None,
        "answer_grounded": None,
        "sop_coverage": "unknown",
        "qc_coverage": "unknown",
        "troubleshooting_coverage": "unknown",
        "benchmark_format_pass": bool(extract_answer(answer, task.get("benchmark"))),
        "score": score,
        "observation_errors": observation_errors,
    }
    if expected:
        labels["sop_coverage"] = "medium" if selected_openclaw else "low"
        labels["qc_coverage"] = "medium" if selected_openclaw else "low"
        labels["troubleshooting_coverage"] = "medium" if selected_openclaw else "low"
    return labels


def load_tasks(config: RunConfig) -> list[dict[str, Any]]:
    payload = read_json(config.tasks_file)
    if isinstance(payload, dict):
        tasks = payload.get("tasks", [])
    else:
        tasks = payload
    if not isinstance(tasks, list):
        raise ValueError("Task manifest must be a list or an object with a 'tasks' list")
    if config.limit is not None:
        tasks = tasks[: config.limit]
    return [dict(task) for task in tasks]


def load_labbench_example(task: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    from biomni.task.lab_bench import lab_bench

    dataset = task.get("dataset", "DbQA")
    index = int(task.get("index", 0))
    data_dir = config.labbench_data_dir or config.data_dir
    bench = lab_bench(path=str(data_dir), dataset=dataset)
    example = bench.get_example(index)
    return {
        "prompt": example["prompt"],
        "answer": example.get("answer"),
        "task_instance_id": index,
        "task_name": f"lab_bench_{dataset}",
    }


def load_biomni_eval1_from_parquet(task: dict[str, Any], parquet_path: Path) -> dict[str, Any]:
    import pandas as pd

    task_name = str(task["task_name"])
    task_instance_id = int(task["task_instance_id"]) if "task_instance_id" in task else None
    df = pd.read_parquet(parquet_path)
    if "task_name" not in df.columns or "task_instance_id" not in df.columns:
        raise ValueError(f"Biomni-Eval1 parquet is missing task_name/task_instance_id columns: {parquet_path}")

    task_names = sorted(str(x) for x in df["task_name"].unique().tolist())
    if task_name not in task_names:
        matching_tasks = [name for name in task_names if name == task_name or name.startswith(task_name)]
        if not matching_tasks:
            raise ValueError(f"No Biomni-Eval1 task matches {task_name!r}")
        task_name = matching_tasks[0]

    task_df = df[df["task_name"] == task_name].copy()
    ids = set(task_df["task_instance_id"].astype(int).tolist())
    if task_instance_id is None or task_instance_id not in ids:
        row_index = int(task.get("index", 0))
        if row_index >= len(task_df):
            raise ValueError(f"Biomni-Eval1 task {task_name!r} has no row index {row_index}")
        row = task_df.iloc[row_index]
    else:
        row = task_df[task_df["task_instance_id"].astype(int) == task_instance_id].iloc[0]

    return {
        "prompt": row["prompt"],
        "answer": row["answer"],
        "task_instance_id": int(row["task_instance_id"]),
        "task_name": str(row["task_name"]),
    }


def load_biomni_eval1_example(task: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    if config.biomni_eval1_parquet:
        return load_biomni_eval1_from_parquet(task, config.biomni_eval1_parquet)

    from biomni.eval.biomni_eval1 import BiomniEval1

    evaluator = BiomniEval1()
    task_name = str(task["task_name"])
    task_instance_id = int(task["task_instance_id"]) if "task_instance_id" in task else None
    if task_instance_id is None or (task_name, task_instance_id) not in evaluator.instance_map:
        matching_tasks = [name for name in evaluator.list_tasks() if name == task_name or name.startswith(task_name)]
        if not matching_tasks:
            raise ValueError(f"No Biomni-Eval1 task matches {task_name!r}")
        task_name = matching_tasks[0]
        task_df = evaluator.get_instances_by_task(task_name)
        if task_instance_id not in set(task_df["task_instance_id"].astype(int).tolist()):
            row_index = int(task.get("index", 0))
            if row_index >= len(task_df):
                raise ValueError(f"Biomni-Eval1 task {task_name!r} has no row index {row_index}")
            task_instance_id = int(task_df.iloc[row_index]["task_instance_id"])
    instance = evaluator.get_instance(task_name, task_instance_id)
    return {
        "prompt": instance["prompt"],
        "answer": instance["answer"],
        "task_instance_id": task_instance_id,
        "task_name": task_name,
        "evaluator": evaluator,
    }


def resolve_task(task: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    benchmark = str(task.get("benchmark", "custom")).lower()
    resolved = dict(task)
    if task.get("user_query"):
        resolved.setdefault("prompt", task["user_query"])
    elif benchmark == "labbench":
        resolved.update(load_labbench_example(task, config))
    elif benchmark == "biomni_eval1":
        resolved.update(load_biomni_eval1_example(task, config))
    else:
        raise ValueError(f"Task {task.get('task_id')} has no user_query and unsupported benchmark={benchmark}")

    task_id = resolved.get("task_id")
    if not task_id:
        base = f"{benchmark}_{resolved.get('task_name', 'task')}_{resolved.get('task_instance_id', resolved.get('index', 0))}"
        resolved["task_id"] = normalize_id(base)
    resolved["benchmark"] = benchmark
    return resolved


def add_no_execute_guard(prompt: str, task: dict[str, Any], config: RunConfig) -> str:
    no_execute = bool(config.no_execute or task.get("no_execute"))
    if not no_execute:
        return prompt
    guard = """

No-execute instruction: do not run code, do not claim generated execution results,
and answer as a benchmark-focused plan or final answer only. If a final benchmark
answer is required, keep the required answer format.
""".strip()
    return prompt.rstrip() + "\n\n" + guard


def add_teacher_xml_guard(prompt: str, config: RunConfig) -> str:
    if not config.teacher_xml:
        return prompt
    guard = """

Teacher trajectory format requirement:
- Use A1-compatible XML tags so the trajectory can be executed and parsed.
- Use <think> for concise reasoning about resource selection if you include reasoning.
- Use <execute> only if execution is truly required by the benchmark task.
- Use <solution> for the final benchmark answer.
- Do not fabricate execution results.
""".strip()
    return prompt.rstrip() + "\n\n" + guard


def instantiate_agent(config: RunConfig):
    from biomni.agent.a1 import A1

    base_url = config.base_url or os.getenv("OPENAI_BASE_URL")
    api_key = config.api_key or os.getenv("OPENAI_API_KEY") or "EMPTY"
    if config.source == "Custom" and not base_url:
        raise RuntimeError("OPENAI_BASE_URL or --base-url is required for source='Custom'")

    agent = A1(
        path=str(config.data_dir),
        llm=config.model,
        source=config.source,
        base_url=base_url,
        api_key=api_key,
        use_tool_retriever=config.use_tool_retriever,
        expected_data_lake_files=[],
        timeout_seconds=config.timeout_seconds,
    )

    if config.condition == "before_no_openclaw":
        remove_openclaw_knowhow(agent)

    if config.add_biomcp or config.condition == "biomcp_enabled":
        agent.add_mcp(str(config.biomcp_config))

    return agent


def remove_openclaw_knowhow(agent: Any) -> None:
    docs = getattr(agent.know_how_loader, "documents", {})
    to_remove = []
    for doc_id, doc in docs.items():
        name = str(doc.get("name", ""))
        if is_openclaw_id(str(doc_id)) or is_openclaw_id(name):
            to_remove.append(doc_id)
    for doc_id in to_remove:
        agent.know_how_loader.remove_document(doc_id)
    logging.info("Removed %d migrated OpenClaw know-how docs for before_no_openclaw", len(to_remove))
    agent.configure()


def patch_retrieval_capture(agent: Any) -> list[dict[str, Any]]:
    snapshots: list[dict[str, Any]] = []
    original = agent._prepare_resources_for_retrieval

    def capture(prompt: str):
        selected = original(prompt)
        snapshots.append(selected)
        return selected

    agent._prepare_resources_for_retrieval = capture
    return snapshots


def score_task(task: dict[str, Any], parsed_answer: str) -> float | None:
    benchmark = task.get("benchmark")
    if benchmark == "labbench":
        answer = task.get("answer")
        if answer is None:
            return None
        return 1.0 if parsed_answer.strip().upper() == str(answer).strip().upper() else 0.0
    if benchmark == "biomni_eval1":
        evaluator = task.get("evaluator")
        if evaluator is None:
            if task.get("answer") is None:
                return None
            return score_biomni_eval1_without_loader(str(task.get("task_name", "")), parsed_answer, task["answer"])
        return float(evaluator.evaluate(str(task["task_name"]), int(task["task_instance_id"]), parsed_answer))
    if task.get("answer") is not None:
        return 1.0 if parsed_answer.strip() == str(task["answer"]).strip() else 0.0
    return None


def parse_jsonish(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast_literal_eval(value)


def ast_literal_eval(value: str) -> Any:
    import ast

    return ast.literal_eval(value)


def score_biomni_eval1_without_loader(task_name: str, user_answer: str, ground_truth: Any) -> float:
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


def strip_unserializable(task: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in task.items() if k != "evaluator"}


def run_one(task: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    started = time.time()
    task = resolve_task(task, config)
    prompt = add_no_execute_guard(str(task["prompt"]), task, config)
    prompt = add_teacher_xml_guard(prompt, config)

    logging.info("Running task_id=%s benchmark=%s condition=%s", task["task_id"], task.get("benchmark"), config.condition)

    agent = instantiate_agent(config)
    retrieval_snapshots = patch_retrieval_capture(agent)

    error = None
    log_items: list[str] = []
    final_answer = ""
    for attempt in range(config.max_retries + 1):
        try:
            log_items, final_answer = agent.go(prompt)
            break
        except Exception as exc:
            error = {
                "attempt": attempt,
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            logging.exception("Task failed on attempt %d: %s", attempt, task["task_id"])
            if attempt >= config.max_retries:
                if not config.continue_on_error:
                    raise
                break
            prompt += (
                "\n\nThe previous attempt failed. Fix the trajectory or final answer while preserving the "
                "benchmark-required answer format. Traceback:\n"
                + error["traceback"][-4000:]
            )

    selected = retrieval_snapshots[-1] if retrieval_snapshots else None
    parsed_answer = extract_answer(final_answer, task.get("benchmark"))
    try:
        score = score_task(task, parsed_answer) if not error else None
    except Exception as exc:
        score = 0.0
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "stage": "score",
        }

    observations = compact_observations(log_items)
    observation_errors = has_observation_errors(observations)

    record = {
        "record_id": f"{config.condition}:{task['task_id']}",
        "task_id": task["task_id"],
        "task_family": task.get("task_family"),
        "benchmark": task.get("benchmark"),
        "condition": config.condition,
        "model": config.model,
        "source": config.source,
        "user_query": task.get("prompt"),
        "expected_answer": task.get("answer"),
        "parsed_answer": parsed_answer,
        "score": score,
        "expected_openclaw_skills": task.get("expected_openclaw_skills", []),
        "selected_openclaw_skills": [doc_id for doc_id in selected_know_how_ids(selected) if is_openclaw_id(doc_id)],
        "selected_know_how": selected_know_how_ids(selected),
        "selected_tools": selected_tool_names(selected),
        "selected_libraries": selected_libraries(selected),
        "selected_data_lake": selected_data_lake(selected),
        "biomcp_calls": parse_biomcp_calls(log_items),
        "biomcp_observations": observations,
        "final_answer": final_answer,
        "log": log_items,
        "labels": labels_for_run(task, selected, final_answer, score, observation_errors),
        "distillation_use": task.get("distillation_use", []),
        "resolved_task": strip_unserializable(task),
        "error": error,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - started, 3),
    }
    return record


def summarize(records: list[dict[str, Any]], config: RunConfig) -> dict[str, Any]:
    scored = [r for r in records if isinstance(r.get("score"), (int, float))]
    retrieval_labeled = [r for r in records if r.get("labels", {}).get("retrieval_pass") is not None]
    return {
        "condition": config.condition,
        "model": config.model,
        "source": config.source,
        "tasks": len(records),
        "scored_tasks": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "retrieval_labeled_tasks": len(retrieval_labeled),
        "retrieval_pass_rate": (
            sum(1 for r in retrieval_labeled if r.get("labels", {}).get("retrieval_pass")) / len(retrieval_labeled)
            if retrieval_labeled
            else None
        ),
        "errors": sum(1 for r in records if r.get("error")),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--tasks-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--source", default="Custom")
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default="teacher_deepseek_trajectory")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_REPO / "data")
    parser.add_argument(
        "--labbench-data-dir",
        type=Path,
        default=None,
        help="Directory containing DbQA/SeqQA LabBench folders. Defaults to --data-dir.",
    )
    parser.add_argument(
        "--biomni-eval1-parquet",
        type=Path,
        default=None,
        help="Optional local Biomni-Eval1 parquet. If omitted, the built-in HF loader is used.",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--use-tool-retriever", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--add-biomcp", action="store_true")
    parser.add_argument("--biomcp-config", type=Path, default=DEFAULT_BIOMCP_CONFIG)
    parser.add_argument("--no-execute", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--teacher-xml", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Resolve and validate tasks without calling A1/LLM.")
    args = parser.parse_args()

    return RunConfig(
        repo=args.repo.resolve(),
        tasks_file=args.tasks_file,
        output_dir=args.output_dir,
        model=args.model,
        source=args.source,
        condition=args.condition,
        env_file=args.env_file,
        data_dir=args.data_dir,
        labbench_data_dir=args.labbench_data_dir,
        biomni_eval1_parquet=args.biomni_eval1_parquet,
        base_url=args.base_url,
        api_key=args.api_key,
        use_tool_retriever=args.use_tool_retriever,
        add_biomcp=args.add_biomcp,
        biomcp_config=args.biomcp_config,
        no_execute=args.no_execute,
        limit=args.limit,
        timeout_seconds=args.timeout_seconds,
        sleep_seconds=args.sleep_seconds,
        max_retries=args.max_retries,
        continue_on_error=args.continue_on_error,
        teacher_xml=args.teacher_xml,
        dry_run=args.dry_run,
    )


def main() -> int:
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(config.output_dir)

    os.chdir(config.repo)
    os.environ["PYTHONPATH"] = str(config.repo) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    load_env_file(config.env_file)

    tasks = load_tasks(config)
    if config.dry_run:
        resolved_tasks = []
        for task in tasks:
            try:
                resolved = resolve_task(task, config)
                resolved_tasks.append(strip_unserializable(resolved))
            except Exception as exc:
                resolved_tasks.append(
                    {
                        "task_id": task.get("task_id"),
                        "error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        },
                    }
                )
        write_json(config.output_dir / "dry_run_tasks.json", resolved_tasks)
        write_json(
            config.output_dir / "summary.json",
            {
                "dry_run": True,
                "tasks": len(resolved_tasks),
                "errors": sum(1 for task in resolved_tasks if task.get("error")),
                "output": str(config.output_dir / "dry_run_tasks.json"),
            },
        )
        logging.info("Dry run resolved %d tasks with %d errors", len(resolved_tasks), sum(1 for task in resolved_tasks if task.get("error")))
        return 0 if not any(task.get("error") for task in resolved_tasks) else 1

    records: list[dict[str, Any]] = []
    for index, task in enumerate(tasks, start=1):
        try:
            record = run_one(task, config)
        except Exception as exc:
            if not config.continue_on_error:
                raise
            task_id = task.get("task_id", f"task_{index}")
            record = {
                "record_id": f"{config.condition}:{task_id}",
                "task_id": task_id,
                "condition": config.condition,
                "model": config.model,
                "source": config.source,
                "score": None,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        records.append(record)
        write_json(config.output_dir / f"{normalize_id(record['task_id'])}.json", record)
        write_json(config.output_dir / "results.json", records)
        write_json(config.output_dir / "summary.json", summarize(records, config))
        if config.sleep_seconds:
            time.sleep(config.sleep_seconds)

    summary = summarize(records, config)
    logging.info("Finished %d tasks. mean_score=%s errors=%s", summary["tasks"], summary["mean_score"], summary["errors"])
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
