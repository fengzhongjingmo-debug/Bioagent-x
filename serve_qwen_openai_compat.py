#!/usr/bin/env python3
"""Minimal OpenAI-compatible chat server for local Qwen A0/A1 agent eval.

This intentionally mirrors run_qwen_local_direct_eval.py model loading so the
A0/A1 agent comparison adds only a thin HTTP wrapper around the already-verified
local transformers/peft path.
"""

from __future__ import annotations

import argparse
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--allow-sampling", action="store_true")
    return parser.parse_args()


def load_model(args: argparse.Namespace):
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
    model = model_cls.from_pretrained(str(args.model_path), **kwargs)
    adapter_module_count = None
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter_path))
        adapter_modules = [name for name, _ in model.named_modules() if ".lora_" in name or name.endswith(".lora_A")]
        adapter_module_count = len(adapter_modules)
        if not adapter_modules:
            raise RuntimeError("Adapter path was provided but no LoRA modules were attached.")
    model.eval()
    return tokenizer, model, model_cls.__name__, adapter_module_count


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    chunks.append(item["text"])
                elif isinstance(item.get("content"), str):
                    chunks.append(item["content"])
            elif isinstance(item, str):
                chunks.append(item)
        return "\n".join(chunks)
    return "" if content is None else str(content)


def normalize_messages(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, list):
        return [{"role": "user", "content": content_to_text(messages)}]
    out: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            out.append({"role": "user", "content": content_to_text(message)})
            continue
        role = str(message.get("role") or "user")
        if role not in {"system", "user", "assistant", "tool"}:
            role = "user"
        out.append({"role": role, "content": content_to_text(message.get("content"))})
    return out or [{"role": "user", "content": ""}]


def first_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_inputs(tokenizer, messages: list[dict[str, str]], enable_thinking: bool):
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=enable_thinking,
        )
    except TypeError:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
    if hasattr(encoded, "input_ids"):
        return encoded["input_ids"], encoded.get("attention_mask")
    return encoded, None


def apply_stop(text: str, stop: Any) -> str:
    stops: list[str]
    if isinstance(stop, str):
        stops = [stop]
    elif isinstance(stop, list):
        stops = [s for s in stop if isinstance(s, str) and s]
    else:
        stops = []
    cut = len(text)
    for s in stops:
        idx = text.find(s)
        if idx >= 0:
            cut = min(cut, idx)
    return text[:cut]


args = parse_args()
print(f"[serve] loading model_path={args.model_path} adapter_path={args.adapter_path} served_model_name={args.served_model_name} load_in_4bit={args.load_in_4bit}", flush=True)
torch.manual_seed(20260503)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(20260503)

tokenizer, model, model_loader, adapter_module_count = load_model(args)
print(f"[serve] loaded model_loader={model_loader} adapter_module_count={adapter_module_count}", flush=True)
app = FastAPI()


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {
                "id": args.served_model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
                "model_path": str(args.model_path),
                "adapter_path": str(args.adapter_path) if args.adapter_path else None,
                "model_loader": model_loader,
                "adapter_module_count": adapter_module_count,
                "load_in_4bit": args.load_in_4bit,
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    if body.get("stream"):
        return JSONResponse({"error": {"message": "stream=true is not supported by this minimal server"}}, status_code=400)

    messages = normalize_messages(body.get("messages"))
    max_new_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or args.max_new_tokens)
    max_new_tokens = max(1, min(max_new_tokens, args.max_new_tokens))
    temperature = float(body.get("temperature") or 0.0)
    do_sample = bool(args.allow_sampling and temperature > 0)

    started = time.time()
    input_ids, attention_mask = build_inputs(tokenizer, messages, args.enable_thinking)
    device = first_device(model)
    input_ids = input_ids.to(device)
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = attention_mask.to(device)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0, input_ids.shape[-1]:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    decoded = apply_stop(decoded, body.get("stop"))
    completion_tokens = int(new_tokens.shape[-1])

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": args.served_model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": decoded},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": int(input_ids.shape[-1]),
            "completion_tokens": completion_tokens,
            "total_tokens": int(input_ids.shape[-1]) + completion_tokens,
        },
        "server_timing": {"elapsed_seconds": round(time.time() - started, 3)},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
