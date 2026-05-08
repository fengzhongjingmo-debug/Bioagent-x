import datetime
import json
import pathlib


base_output = pathlib.Path(os.environ.get("BIOAGENTX_OUTPUT_DIR", "outputs"))
root = pathlib.Path(
    os.environ.get(
        "DISTILLED_DBQA_DIR",
        str(base_output / "labbench_direct_qwen35_distilled_s1_answer_only_full_v1"),
    )
)
main = root / "DbQA"
rows = json.loads((main / "results.json").read_text(encoding="utf-8"))
by_index = {int(row["index"]): row for row in rows}

for idx in (420, 434):
    repair_path = root / "repairs" / f"DbQA_{idx}" / "results.json"
    repair_rows = json.loads(repair_path.read_text(encoding="utf-8"))
    repaired = repair_rows[0]
    repaired["repair_note"] = (
        "Repaired from single-item rerun after main-run timeout; "
        "same direct runner/model/base_url, workers=1."
    )
    by_index[idx] = repaired

merged = [by_index[idx] for idx in sorted(by_index)]
(main / "results.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

for idx in (420, 434):
    record = by_index[idx]
    (main / f"DbQA_{idx}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

scored = [row for row in merged if isinstance(row.get("score"), (int, float))]
summary = {
    "benchmark": "LabBench",
    "mode": "direct_llm",
    "dataset": "DbQA",
    "model": "qwen35-s1",
    "records": len(merged),
    "scored_records": len(scored),
    "mean_score": sum(float(row["score"]) for row in scored) / len(scored) if scored else None,
    "errors": sum(1 for row in merged if row.get("error")),
    "workers": "main workers=2; repairs workers=1 for indices 420,434; index 423 remains timeout/incomplete",
    "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
(main / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
