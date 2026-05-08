#!/usr/bin/env python3
"""Build an English LabBench standalone direct-LLM comparison report."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path


ROOT = Path(os.environ.get("BIOAGENTX_ROOT", ".")).resolve()
OUTPUTS = Path(os.environ.get("BIOAGENTX_OUTPUT_DIR", str(ROOT / "outputs"))).resolve()
REPORT = Path(
    os.environ.get(
        "LABBENCH_REPORT",
        "reports/labbench_standalone_qwen35_vs_deepseek_v4pro_report_en.md",
    )
)

DATASETS = ["DbQA", "FigQA", "LitQA2", "ProtocolQA", "SuppQA", "TableQA"]
RUNS = {
    "raw": {
        "label": "Raw Qwen3.5 local",
        "root": Path(os.environ.get("RAW_LABBENCH_DIR", str(OUTPUTS / "labbench_direct_qwen35_raw_answer_only_full_v1"))),
    },
    "distilled": {
        "label": "Distilled Qwen3.5 local",
        "root": Path(
            os.environ.get(
                "DISTILLED_LABBENCH_DIR",
                str(OUTPUTS / "labbench_direct_qwen35_distilled_s1_answer_only_full_v1"),
            )
        ),
    },
    "deepseek": {
        "label": "DeepSeek V4-Pro API",
        "root": Path(os.environ.get("DEEPSEEK_LABBENCH_DIR", str(OUTPUTS / "labbench_direct_deepseek_answer_only_v1"))),
    },
}


def pct(value: float | None) -> str:
    return "incomplete" if value is None else f"{value * 100:.2f}%"


def signed_pct(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "NA"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.2f} pp"


def rel_gain(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old == 0:
        return None
    return (new - old) / old


def rel_pct(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "NA"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.1f}%"


def table_row(cells: list[object]) -> str:
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def load_summary(run_key: str, dataset: str) -> dict | None:
    path = RUNS[run_key]["root"] / dataset / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_records(run_key: str, dataset: str) -> dict[int, dict]:
    path = RUNS[run_key]["root"] / dataset / "results.json"
    if not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {int(row["index"]): row for row in rows}


def score(row: dict | None) -> float | None:
    value = row.get("score") if row else None
    return float(value) if isinstance(value, (int, float)) else None


def compare_pair(left_records: dict[int, dict], right_records: dict[int, dict]) -> dict[str, int]:
    wins = losses = ties = skipped = 0
    shared = sorted(set(left_records) & set(right_records))
    for idx in shared:
        left_score = score(left_records[idx])
        right_score = score(right_records[idx])
        if left_score is None or right_score is None:
            skipped += 1
        elif left_score > right_score:
            wins += 1
        elif left_score < right_score:
            losses += 1
        else:
            ties += 1
    return {"aligned": len(shared), "wins": wins, "losses": losses, "ties": ties, "skipped": skipped}


def summarize_run(run_key: str) -> dict[str, float | int | None]:
    total_records = 0
    total_scored = 0
    total_score = 0.0
    total_errors = 0
    means: list[float] = []
    for dataset in DATASETS:
        summary = load_summary(run_key, dataset)
        if not summary:
            continue
        total_records += int(summary.get("records") or 0)
        scored = int(summary.get("scored_records") or 0)
        total_scored += scored
        mean = summary.get("mean_score")
        if isinstance(mean, (int, float)):
            means.append(float(mean))
            total_score += float(mean) * scored
        total_errors += int(summary.get("errors") or 0)
    return {
        "records": total_records,
        "scored": total_scored,
        "micro": total_score / total_scored if total_scored else None,
        "macro": sum(means) / len(means) if means else None,
        "errors": total_errors,
    }


def main() -> int:
    summaries = {run: {dataset: load_summary(run, dataset) for dataset in DATASETS} for run in RUNS}
    records = {run: {dataset: load_records(run, dataset) for dataset in DATASETS} for run in RUNS}
    totals = {run: summarize_run(run) for run in RUNS}

    lines: list[str] = []
    lines.append("# LabBench Standalone Direct-LLM Comparison")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("- This report compares LabBench standalone direct-LLM results only.")
    lines.append("- The local runner is a custom reproducibility wrapper, not an official LabBench runner.")
    lines.append("- A1/tool/MCP behavior is not mixed into the direct-LLM scores.")
    lines.append("- Biomni-Eval1 LabBench subset results are listed separately and are not merged into standalone LabBench scores.")
    lines.append("- DeepSeek standalone LabBench summaries were verified as `deepseek-v4-pro`, not flash.")
    lines.append("")
    lines.append("## Overall Summary")
    lines.append("")
    lines.append(table_row(["Model", "Records", "Scored", "Micro mean", "Macro mean", "Errors"]))
    lines.append(table_row(["---", "---:", "---:", "---:", "---:", "---:"]))
    for run_key in ["raw", "distilled", "deepseek"]:
        total = totals[run_key]
        lines.append(table_row([RUNS[run_key]["label"], total["records"], total["scored"], pct(total["micro"]), pct(total["macro"]), total["errors"]]))
    lines.append("")
    lines.append("Micro mean is weighted by scored records. Macro mean is the unweighted average across the six full standalone subsets.")
    lines.append("")
    lines.append("## Subset Results")
    lines.append("")
    lines.append(table_row(["Subset", "Raw mean", "Raw n/e", "Distilled mean", "Distilled n/e", "DeepSeek mean", "DeepSeek n/e", "Distilled - Raw", "Relative gain", "Distilled - DeepSeek"]))
    lines.append(table_row(["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]))
    for dataset in DATASETS:
        raw = summaries["raw"][dataset]
        dist = summaries["distilled"][dataset]
        deep = summaries["deepseek"][dataset]
        raw_mean = raw.get("mean_score") if raw else None
        dist_mean = dist.get("mean_score") if dist else None
        deep_mean = deep.get("mean_score") if deep else None
        lines.append(table_row([
            dataset,
            pct(raw_mean),
            f"{raw.get('records')}/{raw.get('errors')}" if raw else "missing",
            pct(dist_mean),
            f"{dist.get('records')}/{dist.get('errors')}" if dist else "missing",
            pct(deep_mean),
            f"{deep.get('records')}/{deep.get('errors')}" if deep else "missing",
            signed_pct(dist_mean - raw_mean if dist_mean is not None and raw_mean is not None else None),
            rel_pct(rel_gain(dist_mean, raw_mean)),
            signed_pct(dist_mean - deep_mean if dist_mean is not None and deep_mean is not None else None),
        ]))
    lines.append("")
    lines.append("## Per-Question Win/Loss/Tie")
    lines.append("")
    lines.append(table_row(["Subset", "Distilled vs Raw", "Distilled vs DeepSeek", "Raw vs DeepSeek"]))
    lines.append(table_row(["---", "---:", "---:", "---:"]))
    for dataset in DATASETS:
        dvr = compare_pair(records["distilled"][dataset], records["raw"][dataset])
        dvd = compare_pair(records["distilled"][dataset], records["deepseek"][dataset])
        rvd = compare_pair(records["raw"][dataset], records["deepseek"][dataset])
        fmt = lambda c: f"W{c['wins']} / L{c['losses']} / T{c['ties']} / skipped {c['skipped']}"
        lines.append(table_row([dataset, fmt(dvr), fmt(dvd), fmt(rvd)]))
    lines.append("")
    lines.append("## Biomni-Eval1 LabBench Subset Appendix")
    lines.append("")
    lines.append(table_row(["Eval1 subset", "Raw Qwen3.5 direct", "Distilled Qwen3.5 direct", "DeepSeek V4-Pro direct"]))
    lines.append(table_row(["---", "---:", "---:", "---:"]))
    lines.append(table_row(["`lab_bench_dbqa`", "26.00%", "72.00%", "42.00%"]))
    lines.append(table_row(["`lab_bench_seqqa`", "6.00%", "50.00%", "incomplete"]))
    lines.append("")
    lines.append("DeepSeek V4-Pro thinking mode produced empty `message.content` for Eval1 `lab_bench_seqqa` under the current direct-LLM API/runner configuration. These runs are marked incomplete rather than counted as model zero scores.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
