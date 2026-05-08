#!/usr/bin/env python3
"""Audit upstream A1 pilot records for trainable action/observation traces."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ACTION_RE = re.compile(r"(action|tool[_ -]?call|function[_ -]?call|selected_tools?)", re.I)
OBS_RE = re.compile(r"(observation|tool[_ -]?result|result|output)", re.I)
EXECUTE_TAG_RE = re.compile(r"<execute\b[^>]*>(.*?)</execute>|<execute\b[^>]*>(.*?)(?=<observation>|<solution>|$)", re.I | re.S)
OBS_TAG_RE = re.compile(r"<observation\b[^>]*>(.*?)</observation>|<observation\b[^>]*>(.*?)(?=<execute>|<solution>|$)", re.I | re.S)
SOLUTION_TAG_RE = re.compile(r"<solution\b[^>]*>(.*?)</solution>|<solution\b[^>]*>(.*?)$", re.I | re.S)
BAD_RE = re.compile(
    r"(traceback|exception|tool call failed|permission denied|no such file|timeout|rate limit|api error)",
    re.I,
)
OBS_ERROR_RE = re.compile(
    r"(^|\b)(error|exception|traceback|failed|failure|timeout|api error|rate limit|none of .* are in the .*columns)(\b|:)",
    re.I,
)


def walk(obj: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(obj, dict):
        for key, val in obj.items():
            new_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield new_prefix, val
            yield from walk(val, new_prefix)
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            new_prefix = f"{prefix}[{idx}]"
            yield new_prefix, val
            yield from walk(val, new_prefix)


def compact_text(obj: Any, max_chars: int = 500_000) -> str:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    return text[:max_chars]


def tag_matches(pattern: re.Pattern[str], text: str) -> list[str]:
    out = []
    for match in pattern.finditer(text):
        val = next((x for x in match.groups() if x), "")
        val = val.strip()
        if val:
            out.append(val)
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def audit_record(row: dict[str, Any]) -> tuple[str, list[str], dict[str, Any]]:
    reasons: list[str] = []
    evidence: dict[str, Any] = {}

    if row.get("error"):
        reasons.append("runner_error")

    trace = row.get("trace_like_attrs") or {}
    if not trace:
        reasons.append("missing_trace_like_attrs")

    action_keys = []
    obs_keys = []
    nonempty_obs = 0
    execute_tags = []
    observation_tags = []
    solution_tags = []
    observation_error_tags = []
    for key, val in walk(trace):
        if ACTION_RE.search(key):
            action_keys.append(key)
        if OBS_RE.search(key):
            obs_keys.append(key)
            if val not in (None, "", [], {}):
                nonempty_obs += 1
        if isinstance(val, str):
            execute_tags.extend(tag_matches(EXECUTE_TAG_RE, val))
            obs_vals = tag_matches(OBS_TAG_RE, val)
            observation_tags.extend(obs_vals)
            solution_tags.extend(tag_matches(SOLUTION_TAG_RE, val))
            observation_error_tags.extend(obs for obs in obs_vals if OBS_ERROR_RE.search(obs))

    if not action_keys and not execute_tags:
        reasons.append("missing_action_like_keys")
    if not obs_keys and not observation_tags:
        reasons.append("missing_observation_like_keys")
    if obs_keys and nonempty_obs == 0 and not observation_tags:
        reasons.append("empty_observations")
    if observation_error_tags:
        reasons.append("observation_error_text")

    text = compact_text(row)
    bad_match = BAD_RE.search(text)
    if bad_match:
        reasons.append(f"bad_text:{bad_match.group(1).lower()}")

    evidence["action_like_key_count"] = len(action_keys)
    evidence["observation_like_key_count"] = len(obs_keys)
    evidence["nonempty_observation_like_count"] = nonempty_obs
    evidence["execute_tag_count"] = len(execute_tags)
    evidence["observation_tag_count"] = len(observation_tags)
    evidence["solution_tag_count"] = len(solution_tags)
    evidence["observation_error_tag_count"] = len(observation_error_tags)
    evidence["action_like_key_examples"] = action_keys[:20]
    evidence["observation_like_key_examples"] = obs_keys[:20]
    evidence["execute_tag_examples"] = execute_tags[:3]
    evidence["observation_tag_examples"] = observation_tags[:3]
    evidence["observation_error_examples"] = observation_error_tags[:3]

    status = "clean_candidate" if not reasons else "reject"
    return status, sorted(set(reasons)), evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean_path = args.output_dir / "clean_trace_candidates.jsonl"
    rejected_path = args.output_dir / "rejected_trace_candidates.jsonl"
    summary_path = args.output_dir / "summary.json"

    rows = load_jsonl(args.records_jsonl)
    clean = []
    rejected = []
    reason_counts: Counter[str] = Counter()

    for row in rows:
        status, reasons, evidence = audit_record(row)
        wrapped = {
            "task_id": row.get("task_id"),
            "status": status,
            "reasons": reasons,
            "evidence": evidence,
            "record": row,
        }
        if status == "clean_candidate":
            clean.append(wrapped)
        else:
            rejected.append(wrapped)
            for reason in reasons:
                reason_counts[reason] += 1

    with clean_path.open("w", encoding="utf-8") as f:
        for row in clean:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with rejected_path.open("w", encoding="utf-8") as f:
        for row in rejected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "records": len(rows),
        "clean_candidates": len(clean),
        "rejected": len(rejected),
        "clean_path": str(clean_path),
        "rejected_path": str(rejected_path),
        "reject_reasons": dict(reason_counts.most_common()),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
