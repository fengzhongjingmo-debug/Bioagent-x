"""Smoke test Biomni A1 -> BioMCP integration.

This verifies that Biomni can load BioMCP as an MCP server, discover the
read-only `biomcp(command: str)` tool, register it in A1, and call a few
biomedical context queries. This is not part of the OpenClaw skill migration
loader; migrated OpenClaw skills remain non-executable workflow guidance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from biomni.agent.a1 import A1


def compact(value: object, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    if len(text) > limit:
        return text[:limit] + "\n... [truncated]"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Biomni BioMCP smoke tests")
    parser.add_argument(
        "--config",
        default="$BIOAGENTX_ROOT/tutorials/examples/add_biomcp_server/biomcp_config.yaml",
        help="Path to the BioMCP MCP config YAML.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    parser.add_argument("--limit", type=int, default=4000, help="Characters to keep per command result.")
    args = parser.parse_args()

    agent = A1(
        path="$BIOAGENTX_ROOT/data",
        use_tool_retriever=True,
        expected_data_lake_files=[],
    )
    agent.add_mcp(args.config)

    custom_tools = agent.list_custom_tools()
    if "biomcp" not in custom_tools:
        raise RuntimeError(f"BioMCP tool was not registered. Custom tools: {custom_tools}")

    biomcp = agent.get_custom_tool("biomcp")
    if biomcp is None:
        raise RuntimeError("BioMCP tool lookup failed after registration")

    commands = [
        "get gene BRAF",
        'get variant "BRAF V600E" clinvar',
        "search article -g BRAF --limit 3",
        "search trial -c melanoma -s recruiting --limit 3",
    ]

    results = []
    for command in commands:
        print(f"\n=== BioMCP command: {command} ===")
        try:
            result = biomcp(command=command)
            text = compact(result, args.limit)
            print(text)
            results.append({"command": command, "ok": True, "result": text})
        except Exception as exc:
            print(f"ERROR: {exc}")
            results.append({"command": command, "ok": False, "error": str(exc)})

    payload = {
        "registered_tools": custom_tools,
        "commands": results,
        "all_ok": all(item["ok"] for item in results),
    }

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote smoke results: {output}")

    if not payload["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
