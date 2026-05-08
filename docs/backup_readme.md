# Biomni improvement backup notes

This backup captures the reproducible Biomni improvement work from the LabBench / Eval1 / local Qwen / DeepSeek comparison run.

Included in the main backup package:

- `$BIOAGENTX_ROOT`
  - Biomni working tree and local scripts.
  - MCP / local service / benchmark runner scripts found in this working tree.
  - LabBench standalone direct LLM outputs:
    - `outputs/labbench_direct_qwen35_raw_answer_only_full_v1`
    - `outputs/labbench_direct_qwen35_distilled_s1_answer_only_full_v1`
    - `outputs/labbench_direct_deepseek_answer_only_v1`
  - Biomni-Eval1 direct LLM outputs:
    - `outputs/eval1_direct_qwen35_raw_full_v1`
    - `outputs/eval1_direct_qwen35_distilled_s1_full_v1`
    - `outputs/biomni_eval1_direct_deepseek_all_no_seqqa_v1`
  - Chinese reports:
    - `reports/labbench_standalone_qwen35_vs_deepseek_v4pro_report_en.md`
    - `outputs/eval1_qwen35_vs_deepseek_teacher_433_brief.md`
  - Distilled Qwen LoRA adapter:
    - `outputs/qwen35_9b_lora_answer_only_v1`
- biomedical skill source package
  - Biomedical skill migration materials for Biomni.
- Workspace helper scripts used to audit and regenerate the final report:
  - `build_labbench_standalone_report.py`
  - `repair_distilled_dbqa_summary.py`
  - `audit_biomni_backup_paths.py`

Not included in the main backup package:

- Raw Qwen base model weights at `$QWEN35_BASE_MODEL` are large and are not embedded in the main package by default.
- The backup includes service scripts and references needed to use that model path.
- Use `download_qwen35_base_model.sh` to download the base model into `$QWEN35_BASE_MODEL`.
- If the exact upstream model ID differs in your environment, set `MODEL_ID=...` before running the download script.

Important reproducibility notes:

- Raw local direct LLM service:
  - model: `qwen35-raw`
  - base_url: `http://127.0.0.1:8011/v1`
- Distilled local direct LLM service:
  - model: `qwen35-s1`
  - base_url: `http://127.0.0.1:8012/v1`
  - api-key: local placeholder key, not a real secret
- Do not keep 8011 raw and 8012 distilled services resident at the same time unless GPU memory is explicitly managed.
- LabBench standalone and Biomni-Eval1 LabBench subset scores are separate benchmark/evaluator口径 and should not be merged into one score.
