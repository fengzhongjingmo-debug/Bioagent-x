#!/usr/bin/env python3
"""Build clean SFT JSONL records from old Biomni A1 LabBench JSONL outputs."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


DEFAULT_REPO = Path(os.environ.get("BIOAGENTX_ROOT", ".")).resolve()
DEFAULT_OLD_LABBENCH = Path(os.environ.get("OLD_LABBENCH_JSONL", "outputs/labbench/DbQA.jsonl"))
DEFAULT_LABBENCH_DATA = Path(
    os.environ.get("LABBENCH_DATA_DIR", str(DEFAULT_REPO / "data/biomni_data/benchmark"))
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def compact(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated]"


def normalize_assistant(raw_response: str, prediction: str) -> str:
    text = str(raw_response or "").strip()
    if not text:
        return f"<solution>[ANSWER]{prediction}[/ANSWER]</solution>"
    replacements = {
        "âœ“": "[done]",
        "вњ“": "[done]",
        "âœ—": "[not done]",
        "вњ—": "[not done]",
        "вЂ”": "-",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"^My apologies\.\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^You're right,\s*I apologize[^.]*\.\s*", "", text, flags=re.IGNORECASE)
    if "<solution>" not in text.lower():
        text = text.rstrip() + f"\n\n<solution>[ANSWER]{prediction}[/ANSWER]</solution>"
    return text


def has_error_markers(text: str) -> bool:
    lowered = str(text).lower()
    markers = [
        "traceback",
        "exception",
        "network is unreachable",
        "failed to establish",
        "api error",
        "invalid_request_error",
        "timeout",
    ]
    return any(marker in lowered for marker in markers)


def build_full_dbqa_examples(labbench_data_dir: Path, seed: int = 42) -> dict[str, dict[str, Any]]:
    import numpy as np
    import pandas as pd

    parquet_path = labbench_data_dir / "DbQA" / "train-00000-of-00001.parquet"
    df = pd.read_parquet(parquet_path)
    prompt_template = """The following is a multiple choice question about biology.
Please answer by responding with the letter of the correct answer.
{context_block}
Question: {question}
Options:
{options}

You MUST include the letter of the correct answer within the following tags:
[ANSWER] and [/ANSWER]. For example, '[ANSWER]<answer>[/ANSWER]',
where <answer> is the correct letter. Always answer in exactly this format
of a single letter between the two tags, even if you are unsure.
We require this because we use automatic parsing.
"""
    rng = np.random.default_rng(seed)
    examples: dict[str, dict[str, Any]] = {}
    for index, row in df.iterrows():
        distractors = list(row["distractors"])
        choices = np.array(distractors + [row["ideal"], "Insufficient information to answer the question."], dtype=object)
        rng.shuffle(choices)
        choices = choices.tolist()
        options = "\n".join(f"{chr(ord('A') + i)}. {item}" for i, item in enumerate(choices))
        answer = chr(ord("A") + choices.index(row["ideal"]))
        refrain = chr(ord("A") + choices.index("Insufficient information to answer the question."))
        examples[str(row["id"])] = {
            "index": int(index),
            "prompt": prompt_template.format(context_block="", question=row["question"], options=options),
            "answer": answer,
            "refrain_label": refrain,
        }
    return examples


def build_rows(records: list[dict[str, Any]], examples_by_id: dict[str, dict[str, Any]], answer_limit: int) -> list[dict[str, Any]]:
    system = (
        "You are Biomni/A1 solving LabBench DbQA multiple-choice biomedical database questions. "
        "Provide a concise benchmark-oriented rationale when useful and put the final option in "
        "<solution>[ANSWER]X[/ANSWER]</solution>."
    )
    rows = []
    for record in records:
        if record.get("dataset") != "DbQA":
            continue
        if record.get("error") is not None:
            continue
        if not bool(record.get("correct")):
            continue
        if bool(record.get("refrained")):
            continue
        raw_response = str(record.get("raw_response") or "")
        if has_error_markers(raw_response):
            continue
        old_id = str(record.get("id", ""))
        example = examples_by_id.get(old_id)
        if not example:
            continue
        prompt = str(example["prompt"])
        expected = str(example["answer"])
        if expected != str(record.get("answer", "")).strip().upper():
            continue
        prediction = str(record.get("prediction_for_metrics") or record.get("prediction") or "").strip().upper()
        if not re.fullmatch(r"[A-Z]", prediction):
            continue
        assistant = compact(normalize_assistant(raw_response, prediction), answer_limit)
        index = int(record["index"])
        rows.append(
            {
                "schema": "sft_labbench_dbqa_old_a1_clean",
                "record_id": f"old_biomni_a1_labbench_dbqa:{index}:sft",
                "task_id": f"labbench_dbqa_{index}",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": assistant},
                ],
                "metadata": {
                    "benchmark": "LabBench",
                    "dataset": "DbQA",
                    "source": "old_biomni_a1_jsonl",
                    "index": index,
                    "full_parquet_index": example["index"],
                    "id": old_id,
                    "subtask": record.get("subtask"),
                    "score": 1.0,
                    "expected_answer": record.get("answer"),
                    "reconstructed_answer": expected,
                    "prediction": prediction,
                    "elapsed_seconds": record.get("elapsed_seconds"),
                },
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--old-jsonl", type=Path, default=DEFAULT_OLD_LABBENCH)
    parser.add_argument("--labbench-data-dir", type=Path, default=DEFAULT_LABBENCH_DATA)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--answer-limit", type=int, default=12000)
    args = parser.parse_args()

    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo))
    records = read_jsonl(args.old_jsonl)
    examples_by_id = build_full_dbqa_examples(args.labbench_data_dir)
    rows = build_rows(records, examples_by_id, args.answer_limit)
    write_jsonl(args.output_jsonl, rows)

    summary = {
        "input": str(args.old_jsonl),
        "output": str(args.output_jsonl),
        "input_records": len(records),
        "exported_records": len(rows),
        "filters": {
            "dataset": "DbQA",
            "correct": True,
            "error": None,
            "refrained": False,
            "raw_response_error_markers": False,
        },
    }
    if args.summary_output:
        write_json(args.summary_output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
