#!/usr/bin/env python3
"""Run a small upstream Biomni/A1 trajectory-capture pilot.

This is deliberately a probe, not a benchmark runner. It runs user-provided
queries through upstream Biomni A1, saves final answers, optional PDFs, and a
best-effort JSON dump of likely conversation/history/trace attributes.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import multiprocessing as mp
import os
import re
import signal
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TRACE_ATTR_RE = re.compile(
    r"(conversation|history|message|trace|trajectory|step|log|scratch|memory)",
    re.I,
)


def load_queries(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                row = json.loads(line)
            else:
                row = {"query": line}
            if not isinstance(row, dict):
                raise ValueError(f"Line {idx + 1} is not a JSON object or query string")
            row.setdefault("task_id", f"query_{idx:04d}")
            if not row.get("query"):
                raise ValueError(f"Line {idx + 1} has no query field")
            rows.append(row)
    return rows


def jsonable(value: Any, depth: int = 0, max_depth: int = 5) -> Any:
    if depth > max_depth:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable(v, depth + 1, max_depth) for v in value[:200]]
    if isinstance(value, dict):
        out = {}
        for k, v in list(value.items())[:200]:
            try:
                key = str(k)
            except Exception:  # noqa: BLE001
                key = repr(k)
            out[key] = jsonable(v, depth + 1, max_depth)
        return out
    if hasattr(value, "model_dump"):
        try:
            return jsonable(value.model_dump(), depth + 1, max_depth)
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "__dict__"):
        return jsonable(vars(value), depth + 1, max_depth)
    return repr(value)


def collect_trace_like_attrs(agent: Any) -> dict[str, Any]:
    dump: dict[str, Any] = {}
    for name in sorted(dir(agent)):
        if name.startswith("__") or not TRACE_ATTR_RE.search(name):
            continue
        try:
            value = getattr(agent, name)
        except Exception as exc:  # noqa: BLE001
            dump[name] = {"_attr_error": f"{type(exc).__name__}: {exc}"}
            continue
        if callable(value):
            continue
        dump[name] = jsonable(value)
    return dump


def supported_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(cls)
    except Exception:  # noqa: BLE001
        return kwargs
    params = sig.parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in params}



class TimeoutException(Exception):
    pass


class time_limit:
    def __init__(self, seconds: int | None):
        self.seconds = seconds
        self.old_handler = None

    def __enter__(self):
        if not self.seconds:
            return self
        self.old_handler = signal.signal(signal.SIGALRM, self._handle_timeout)
        signal.alarm(self.seconds)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.seconds:
            signal.alarm(0)
            if self.old_handler is not None:
                signal.signal(signal.SIGALRM, self.old_handler)
        return False

    def _handle_timeout(self, signum, frame):
        raise TimeoutException(f"Timed out after {self.seconds} seconds")




def compact_text(text: str, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def build_direct_fallback_prompt(query: str, partial_text: str, args: argparse.Namespace) -> str:
    guard = "Return only the final answer. For multiple-choice questions, use exactly [ANSWER]X[/ANSWER]. Do not explain."
    partial_text = compact_text(partial_text, args.direct_fallback_context_chars)
    if not partial_text or not args.direct_fallback_use_partial_agent_trace:
        return query.rstrip() + "\n\n" + guard
    return (
        "The Biomni agent did not finish before the time limit. Use the partial agent transcript below only if it helps; "
        "ignore irrelevant, repeated, or erroneous tool/code attempts. Then answer the original question directly.\n\n"
        "[PARTIAL_AGENT_TRANSCRIPT]\n"
        f"{partial_text}\n"
        "[/PARTIAL_AGENT_TRANSCRIPT]\n\n"
        "[ORIGINAL_QUESTION]\n"
        f"{query.rstrip()}\n"
        "[/ORIGINAL_QUESTION]\n\n"
        f"{guard}"
    )


def direct_llm_answer(query: str, args: argparse.Namespace, partial_text: str = "") -> str:
    if not args.base_url:
        raise ValueError("--base-url is required for direct fallback")
    url = args.base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": args.model,
        "temperature": args.direct_fallback_temperature,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a biomedical benchmark solver. Use any provided partial agent transcript as optional evidence. "
                    "Do not call tools. Do not explain. For multiple-choice questions, return exactly one option letter "
                    "inside [ANSWER] and [/ANSWER]."
                ),
            },
            {"role": "user", "content": build_direct_fallback_prompt(query, partial_text, args)},
        ],
    }
    if args.direct_fallback_max_tokens is not None:
        body["max_tokens"] = args.direct_fallback_max_tokens
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key or ''}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=args.direct_fallback_timeout_seconds) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return str(payload["choices"][0]["message"]["content"])


def build_agent_kwargs(args: argparse.Namespace, expected_data_lake_files: list[str] | None) -> dict[str, Any]:
    agent_kwargs: dict[str, Any] = {
        "path": args.data_path,
        "llm": args.model,
        "source": args.source,
    }
    if args.base_url:
        agent_kwargs["base_url"] = args.base_url
    if args.api_key:
        agent_kwargs["api_key"] = args.api_key
    if expected_data_lake_files is not None:
        agent_kwargs["expected_data_lake_files"] = expected_data_lake_files
    if args.recursion_limit is not None:
        agent_kwargs["recursion_limit"] = args.recursion_limit
    return agent_kwargs


def run_agent_inline(
    query: str,
    args: argparse.Namespace,
    expected_data_lake_files: list[str] | None,
    task_id: str,
) -> dict[str, Any]:
    from biomni.agent import A1

    agent = A1(**supported_kwargs(A1, build_agent_kwargs(args, expected_data_lake_files)))
    with time_limit(args.timeout_seconds):
        answer = agent.go(query)
    result: dict[str, Any] = {
        "answer": jsonable(answer),
        "trace_like_attrs": collect_trace_like_attrs(agent),
    }
    if args.save_pdf:
        pdf_path = args.output_dir / f"{task_id}.pdf"
        try:
            agent.save_conversation_history(str(pdf_path))
            result["pdf_path"] = str(pdf_path)
        except Exception as exc:  # noqa: BLE001
            result["pdf_error"] = f"{type(exc).__name__}: {exc}"
    return result


def agent_worker(
    queue: Any,
    transcript_path: str,
    query: str,
    args: argparse.Namespace,
    expected_data_lake_files: list[str] | None,
    task_id: str,
) -> None:
    try:
        with open(transcript_path, "w", encoding="utf-8", errors="replace") as transcript:
            with contextlib.redirect_stdout(transcript), contextlib.redirect_stderr(transcript):
                queue.put({"ok": True, "result": run_agent_inline(query, args, expected_data_lake_files, task_id)})
    except Exception as exc:  # noqa: BLE001
        try:
            queue.put(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
        except Exception:  # noqa: BLE001
            pass


def run_agent_with_optional_fallback_timeout(
    query: str,
    args: argparse.Namespace,
    expected_data_lake_files: list[str] | None,
    task_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not args.agent_timeout_fallback_seconds:
        return run_agent_inline(query, args, expected_data_lake_files, task_id), None

    transcript_path = args.output_dir / f"{task_id}.agent_transcript.txt"
    ctx = mp.get_context("fork")
    queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(
        target=agent_worker,
        args=(queue, str(transcript_path), query, args, expected_data_lake_files, task_id),
    )
    proc.start()
    proc.join(args.agent_timeout_fallback_seconds)
    if proc.is_alive():
        proc.terminate()
        proc.join(args.agent_timeout_fallback_grace_seconds)
        if proc.is_alive():
            proc.kill()
            proc.join(10)
        partial = transcript_path.read_text(encoding="utf-8", errors="replace") if transcript_path.exists() else ""
        return None, {
            "reason": f"Agent hard timed out after {args.agent_timeout_fallback_seconds} seconds",
            "partial_text": partial,
            "transcript_path": str(transcript_path),
            "agent_exitcode": proc.exitcode,
        }
    if queue.empty():
        partial = transcript_path.read_text(encoding="utf-8", errors="replace") if transcript_path.exists() else ""
        return None, {
            "reason": f"Agent child exited without result, exitcode={proc.exitcode}",
            "partial_text": partial,
            "transcript_path": str(transcript_path),
            "agent_exitcode": proc.exitcode,
        }
    payload = queue.get()
    if payload.get("ok"):
        result = payload["result"]
        result["agent_transcript_path"] = str(transcript_path)
        return result, None
    raise RuntimeError(f"Agent child failed: {payload.get('error')}\n{payload.get('traceback', '')}")


def build_harness_info(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "timeout_seconds": args.timeout_seconds,
        "agent_timeout_fallback_seconds": args.agent_timeout_fallback_seconds,
        "direct_fallback_on_timeout": args.direct_fallback_on_timeout,
        "direct_fallback_timeout_seconds": args.direct_fallback_timeout_seconds,
        "direct_fallback_use_partial_agent_trace": args.direct_fallback_use_partial_agent_trace,
        "direct_fallback_context_chars": args.direct_fallback_context_chars,
        "recursion_limit": args.recursion_limit,
        "rest_api_timeout_seconds": args.rest_api_timeout_seconds,
    }

def read_completed(path: Path) -> set[str]:
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = row.get("task_id")
            if task_id:
                completed.add(str(task_id))
    return completed

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-path", default="./data")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", default="Custom")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--save-pdf", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=None)
    parser.add_argument("--agent-timeout-fallback-seconds", type=int, default=None)
    parser.add_argument("--agent-timeout-fallback-grace-seconds", type=int, default=30)
    parser.add_argument("--direct-fallback-on-timeout", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--direct-fallback-timeout-seconds", type=int, default=180)
    parser.add_argument("--direct-fallback-max-tokens", type=int, default=256)
    parser.add_argument("--direct-fallback-temperature", type=float, default=0.0)
    parser.add_argument("--direct-fallback-use-partial-agent-trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--direct-fallback-context-chars", type=int, default=8000)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--recursion-limit", type=int, default=None)
    parser.add_argument("--rest-api-timeout-seconds", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--expected-data-lake-files", default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    summary_path = args.output_dir / "summary.json"

    if args.base_url:
        os.environ["CUSTOM_MODEL_BASE_URL"] = args.base_url
        os.environ["BIOMNI_CUSTOM_BASE_URL"] = args.base_url
    if args.api_key:
        os.environ["CUSTOM_MODEL_API_KEY"] = args.api_key
        os.environ["BIOMNI_CUSTOM_API_KEY"] = args.api_key
    if args.model:
        os.environ["BIOMNI_LLM"] = args.model
        os.environ["BIOMNI_LLM_MODEL"] = args.model
    if args.source:
        os.environ["BIOMNI_SOURCE"] = args.source

    os.environ["BIOMNI_PATH"] = str(args.data_path)
    if args.timeout_seconds is not None:
        os.environ["BIOMNI_TIMEOUT_SECONDS"] = str(args.timeout_seconds)
    if args.recursion_limit is not None:
        os.environ["BIOMNI_RECURSION_LIMIT"] = str(args.recursion_limit)
    if args.rest_api_timeout_seconds is not None:
        os.environ["BIOMNI_REST_API_TIMEOUT_SECONDS"] = str(args.rest_api_timeout_seconds)
    if args.max_tokens is not None:
        os.environ["BIOMNI_CUSTOM_MAX_TOKENS"] = str(args.max_tokens)

    from biomni.config import default_config

    default_config.path = str(args.data_path)
    if args.timeout_seconds is not None:
        default_config.timeout_seconds = args.timeout_seconds
    if args.recursion_limit is not None:
        default_config.recursion_limit = args.recursion_limit
    if args.rest_api_timeout_seconds is not None:
        default_config.rest_api_timeout_seconds = args.rest_api_timeout_seconds
    if args.max_tokens is not None:
        default_config.custom_max_tokens = args.max_tokens
    default_config.llm = args.model
    default_config.source = args.source
    default_config.base_url = args.base_url
    default_config.api_key = args.api_key

    from biomni.agent import A1

    expected_data_lake_files = None
    if args.expected_data_lake_files is not None:
        expected_data_lake_files = [
            x.strip() for x in args.expected_data_lake_files.split(",") if x.strip()
        ]

    queries = load_queries(args.queries_jsonl)[: args.limit]
    ok_count = 0
    error_count = 0
    harness_info = build_harness_info(args)

    completed = read_completed(records_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    with records_path.open(mode, encoding="utf-8") as out:
        for i, row in enumerate(queries):
            task_id = str(row.get("task_id") or f"query_{i:04d}")
            query = str(row["query"])
            if task_id in completed:
                print(f"skip completed {task_id}", flush=True)
                continue
            started = time.time()
            record: dict[str, Any] = {
                "task_id": task_id,
                "query": query,
                "model": args.model,
                "source": args.source,
                "base_url": args.base_url,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "harness": harness_info,
            }
            try:
                agent_result, fallback = run_agent_with_optional_fallback_timeout(
                    query, args, expected_data_lake_files, task_id
                )
                if fallback is None:
                    record.update(agent_result or {})
                    record["execution_mode"] = "agent"
                else:
                    if not args.direct_fallback_on_timeout:
                        raise TimeoutException(fallback.get("reason", "Agent hard timeout"))
                    fallback_started = time.time()
                    partial_text = str(fallback.get("partial_text") or "")
                    direct_answer = direct_llm_answer(query, args, partial_text)
                    record["answer"] = direct_answer
                    record["trace_like_attrs"] = {}
                    record["execution_mode"] = "direct_fallback"
                    record["fallback_reason"] = fallback.get("reason")
                    record["fallback_context_source"] = "partial_agent_transcript" if partial_text else "none"
                    record["fallback_agent_transcript_path"] = fallback.get("transcript_path")
                    record["fallback_agent_transcript_chars"] = len(partial_text)
                    record["fallback_elapsed_seconds"] = round(time.time() - fallback_started, 3)
                ok_count += 1
                record["error"] = None
            except Exception as exc:  # noqa: BLE001
                error_count += 1
                record["answer"] = None
                record["trace_like_attrs"] = {}
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["traceback"] = traceback.format_exc()

            record["elapsed_seconds"] = round(time.time() - started, 3)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()

    summary = {
        "records": sum(1 for _ in records_path.open("r", encoding="utf-8", errors="replace")) if records_path.exists() else 0,
        "planned_records": len(queries),
        "ok": ok_count,
        "errors": error_count,
        "records_path": str(records_path),
        "agent_timeout_fallback_seconds": args.agent_timeout_fallback_seconds,
        "direct_fallback_on_timeout": args.direct_fallback_on_timeout,
        "direct_fallback_timeout_seconds": args.direct_fallback_timeout_seconds,
        "direct_fallback_use_partial_agent_trace": args.direct_fallback_use_partial_agent_trace,
        "recursion_limit": args.recursion_limit,
        "rest_api_timeout_seconds": args.rest_api_timeout_seconds,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
