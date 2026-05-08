"""Run a natural biomedical question demo with BioMCP enabled.

The prompt is intentionally phrased as a domain question, not as a BioMCP
mechanics test. The goal is to show whether Biomni A1 can select and call
BioMCP when answering a biomedical evidence question.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


DEFAULT_REPO = Path("$BIOAGENTX_ROOT")
DEFAULT_ENV_FILE = Path("$BIOMNI_UPSTREAM_ROOT/.env")
DEFAULT_CONFIG = DEFAULT_REPO / "tutorials/examples/add_biomcp_server/biomcp_config.yaml"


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


def selected_tool_names(selected: dict[str, Any]) -> list[str]:
    names = []
    for tool in selected.get("tools", []):
        if isinstance(tool, dict):
            names.append(str(tool.get("name", "")))
        else:
            names.append(str(getattr(tool, "name", tool)))
    return [name for name in names if name]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPO / "outputs/biomcp_biomedical_question_demo")
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--source", default="Custom")
    parser.add_argument("--timeout-seconds", type=int, default=240)
    args = parser.parse_args()

    repo = args.repo.resolve()
    os.chdir(repo)
    os.environ["PYTHONPATH"] = str(repo) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    load_env_file(args.env_file)

    from biomni.agent.a1 import A1

    base_url = os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY") or "EMPTY"
    if args.source == "Custom" and not base_url:
        raise RuntimeError("OPENAI_BASE_URL is required for source='Custom'")

    agent = A1(
        path=str(repo / "data"),
        llm=args.model,
        source=args.source,
        base_url=base_url,
        api_key=api_key,
        use_tool_retriever=True,
        expected_data_lake_files=[],
        timeout_seconds=args.timeout_seconds,
    )
    agent.add_mcp(str(args.config))

    retrieval_snapshots: list[dict[str, Any]] = []
    original_prepare = agent._prepare_resources_for_retrieval

    def capture_prepare(prompt: str):
        selected = original_prepare(prompt)
        retrieval_snapshots.append(selected)
        return selected

    agent._prepare_resources_for_retrieval = capture_prepare  # type: ignore[method-assign]

    prompt = """
A metastatic melanoma patient has a tumor-normal sequencing report with BRAF p.V600E.
The clinical team wants a no-execute biomarker interpretation and trial pre-screen.

Please answer as a biomedical agent:
1. Verify the gene and variant context using available external biomedical evidence tools when useful.
2. Check whether there are recruiting melanoma clinical trials that may be relevant at a high level.
3. Explain how this evidence should be used together with migrated OpenClaw workflow skills for somatic variant interpretation, neoantigen/MHC-binding analysis, and model-validation/survival-analysis guardrails.
4. Separate evidence retrieved from external biomedical sources from workflow/SOP guidance.
5. Do not claim patient eligibility or make treatment recommendations; provide caveats and next checks.
""".strip()

    log, answer = agent.go(prompt)
    selected = retrieval_snapshots[-1] if retrieval_snapshots else {}

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "prompt": prompt,
        "registered_custom_tools": agent.list_custom_tools(),
        "selected_tools": selected_tool_names(selected),
        "selected_know_how": [
            doc.get("id", doc.get("name", "")) for doc in selected.get("know_how", [])
        ],
        "called_biomcp": any("biomcp(" in str(item) for item in log),
        "answer": answer,
        "log": log,
    }
    (output / "biomedical_question_demo.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "biomedical_question_demo.md").write_text(answer, encoding="utf-8")

    report = [
        "# Biomni A1 BioMCP Biomedical Question Demo",
        "",
        "## Prompt",
        "",
        prompt,
        "",
        "## Retrieval / Tool Use",
        "",
        f"- Registered custom tools: {', '.join(payload['registered_custom_tools']) or 'none'}",
        f"- Retriever-selected tools: {', '.join(payload['selected_tools']) or 'none'}",
        f"- BioMCP called in agent log: {payload['called_biomcp']}",
        f"- Retriever-selected migrated OpenClaw skill guidance: {', '.join(payload['selected_know_how']) or 'none'}",
        f"- Answer chars: {len(answer)}",
        "",
        "## Final Answer",
        "",
        answer,
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report[:14]))
    print(f"Outputs written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
