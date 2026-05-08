#!/usr/bin/env python3
"""Run deterministic local Qwen direct eval on a fixed manifest."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ANSWER_PATTERNS = [
    re.compile(r"\[ANSWER\]\s*([A-Z])\s*\[/ANSWER\]", re.I | re.S),
    re.compile(r"<solution>\s*(?:\[ANSWER\])?\s*([A-Z])\s*(?:\[/ANSWER\])?\s*</solution>", re.I | re.S),
    re.compile(r"<answer>\s*([A-Z])\s*</answer>", re.I | re.S),
    re.compile(r"(?:correct\s+answer|final\s+answer|answer)\s*(?:is|:)?\s*(?:option\s*)?([A-Z])\b", re.I),
    re.compile(r"\boption\s+([A-Z])\b", re.I),
    re.compile(r"^\s*([A-Z])\s*$", re.I | re.S),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_answer(text: str) -> str:
    text = text or ""
    for pattern in ANSWER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    match = re.search(r"\b([A-Z])\b", tail, re.I)
    return match.group(1).upper() if match and len(tail.strip()) <= 8 else ""


def summarize(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    scored = [r for r in records if isinstance(r.get("score"), (int, float))]
    by_dataset: dict[str, list[float]] = defaultdict(list)
    errors_by_dataset: Counter[str] = Counter()
    for record in records:
        dataset = str(record.get("dataset"))
        if isinstance(record.get("score"), (int, float)):
            by_dataset[dataset].append(float(record["score"]))
        if record.get("error"):
            errors_by_dataset[dataset] += 1
    return {
        "schema": "qwen_local_direct_eval_summary_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest_jsonl),
        "output_dir": str(args.output_dir),
        "model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "model_loader": getattr(args, "model_loader", None),
        "adapter_module_count": getattr(args, "adapter_module_count", None),
        "load_in_4bit": bool(args.load_in_4bit),
        "max_new_tokens": args.max_new_tokens,
        "records": len(records),
        "scored_records": len(scored),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else None,
        "errors": sum(1 for r in records if r.get("error")),
        "by_dataset": {
            dataset: {
                "records": len(scores),
                "mean_score": sum(scores) / len(scores) if scores else None,
                "errors": int(errors_by_dataset.get(dataset, 0)),
            }
            for dataset, scores in sorted(by_dataset.items())
        },
    }


def load_model(args: argparse.Namespace):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    config = AutoConfig.from_pretrained(str(args.model_path), trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
        "torch_dtype": torch.bfloat16,
    }
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    architectures = set(getattr(config, "architectures", None) or [])
    if "Qwen3_5ForConditionalGeneration" in architectures or (
        hasattr(config, "text_config") and hasattr(config, "vision_config")
    ):
        model_cls = AutoModelForImageTextToText
    else:
        model_cls = AutoModelForCausalLM
    args.model_loader = model_cls.__name__
    args.adapter_module_count = None
    model = model_cls.from_pretrained(str(args.model_path), **kwargs)
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter_path))
        adapter_modules = [name for name, _ in model.named_modules() if ".lora_" in name or name.endswith(".lora_A")]
        args.adapter_module_count = len(adapter_modules)
        if not adapter_modules:
            raise RuntimeError(
                "Loaded adapter path but found no LoRA modules attached. "
                "Check that the base model loader matches the adapter key paths."
            )
    model.eval()
    return tokenizer, model


def build_input(tokenizer, prompt: str, system_prompt: str | None, enable_thinking: bool):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    )
    if hasattr(encoded, "input_ids"):
        return encoded["input_ids"], encoded.get("attention_mask")
    return encoded, None


def run_one(tokenizer, model, item: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    import torch

    start = time.time()
    error = None
    decoded = ""
    try:
        input_ids, attention_mask = build_input(
            tokenizer,
            str(item["prompt"]),
            args.system_prompt,
            args.enable_thinking,
        )
        input_ids = input_ids.to(model.device)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            attention_mask = attention_mask.to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0, input_ids.shape[-1] :]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    except Exception as exc:  # keep the eval resumable and inspectable
        error = {"type": type(exc).__name__, "message": str(exc)}

    parsed = parse_answer(decoded)
    expected = str(item["expected_answer"]).strip().upper()
    score = None if error else (1.0 if parsed == expected else 0.0)
    return {
        "schema": "qwen_local_direct_eval_record_v1",
        "manifest_row_id": item.get("manifest_row_id"),
        "benchmark": item.get("benchmark"),
        "dataset": item.get("dataset"),
        "index": item.get("index"),
        "id": item.get("id"),
        "subtask": item.get("subtask"),
        "expected_answer": expected,
        "refrain_label": item.get("refrain_label"),
        "parsed_answer": parsed,
        "score": score,
        "generation": decoded,
        "error": error,
        "duration_seconds": round(time.time() - start, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=20260503)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    existing = load_jsonl(records_path) if args.resume and records_path.exists() else []
    done_ids = {str(r.get("manifest_row_id")) for r in existing}
    manifest = load_jsonl(args.manifest_jsonl)
    if args.limit is not None:
        manifest = manifest[: args.limit]

    tokenizer, model = load_model(args)
    records = list(existing)
    for item in manifest:
        if str(item.get("manifest_row_id")) in done_ids:
            continue
        record = run_one(tokenizer, model, item, args)
        records.append(record)
        append_jsonl(records_path, record)
        write_json(args.output_dir / "summary.json", summarize(records, args))
        print(
            json.dumps(
                {
                    "row": record["manifest_row_id"],
                    "dataset": record["dataset"],
                    "index": record["index"],
                    "score": record["score"],
                    "parsed": record["parsed_answer"],
                    "expected": record["expected_answer"],
                    "seconds": record["duration_seconds"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    write_json(args.output_dir / "summary.json", summarize(records, args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

