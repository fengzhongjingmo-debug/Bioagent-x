# LabBench Standalone Direct-LLM Comparison

Generated from the audited full LabBench standalone direct-LLM runs.

## Scope

- This report compares **LabBench standalone benchmark** direct-LLM results only.
- The local runner is a custom reproducibility wrapper, not an official
  LabBench runner.
- A1/tool/MCP behavior is not mixed into these direct-LLM scores.
- Biomni-Eval1 LabBench subset results are reported in a separate appendix and
  are not merged into standalone LabBench scores.
- DeepSeek standalone LabBench summaries were verified as `deepseek-v4-pro`,
  not flash.

## Overall Summary

| Model | Records | Scored | Micro mean | Macro mean | Errors |
|---|---:|---:|---:|---:|---:|
| Raw Qwen3.5 local | 1334 | 1334 | 25.19% | 25.76% | 0 |
| Distilled Qwen3.5 local | 1334 | 1333 | 51.24% | 47.97% | 1 |
| DeepSeek V4-Pro API | 1334 | 1334 | 36.13% | 34.21% | 1 |

Micro mean is weighted by scored records. Macro mean is the unweighted average
across the six full standalone subsets.

## Subset Results

| Subset | Raw mean | Raw n/e | Distilled mean | Distilled n/e | DeepSeek mean | DeepSeek n/e | Distilled - Raw | Relative gain | Distilled - DeepSeek |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DbQA | 25.96% | 520/0 | 62.81% | 520/1 | 43.27% | 520/1 | +36.85 pp | +141.9% | +19.54 pp |
| FigQA | 13.81% | 181/0 | 33.15% | 181/0 | 18.78% | 181/0 | +19.34 pp | +140.0% | +14.36 pp |
| LitQA2 | 33.17% | 199/0 | 50.75% | 199/0 | 47.74% | 199/0 | +17.59 pp | +53.0% | +3.02 pp |
| ProtocolQA | 37.96% | 108/0 | 61.11% | 108/0 | 48.15% | 108/0 | +23.15 pp | +61.0% | +12.96 pp |
| SuppQA | 23.17% | 82/0 | 40.24% | 82/0 | 24.39% | 82/0 | +17.07 pp | +73.7% | +15.85 pp |
| TableQA | 20.49% | 244/0 | 39.75% | 244/0 | 22.95% | 244/0 | +19.26 pp | +94.0% | +16.80 pp |

`n/e` means records/errors. The distilled DbQA run has one timeout/incomplete
record at index 423 under the current local API/runner setting.

## Per-Question Win/Loss/Tie

The following counts are computed only when record indices are aligned and both
sides have numeric scores. Timeout/incomplete records are counted as skipped.

| Subset | Distilled vs Raw | Distilled vs DeepSeek | Raw vs DeepSeek |
|---|---:|---:|---:|
| DbQA | W226 / L34 / T259 / skipped 1 | W117 / L16 / T386 / skipped 1 | W61 / L151 / T308 / skipped 0 |
| FigQA | W44 / L9 / T128 / skipped 0 | W35 / L9 / T137 / skipped 0 | W16 / L25 / T140 / skipped 0 |
| LitQA2 | W43 / L8 / T148 / skipped 0 | W18 / L12 / T169 / skipped 0 | W19 / L48 / T132 / skipped 0 |
| ProtocolQA | W31 / L6 / T71 / skipped 0 | W17 / L3 / T88 / skipped 0 | W14 / L25 / T69 / skipped 0 |
| SuppQA | W17 / L3 / T62 / skipped 0 | W14 / L1 / T67 / skipped 0 | W10 / L11 / T61 / skipped 0 |
| TableQA | W54 / L7 / T183 / skipped 0 | W45 / L4 / T195 / skipped 0 | W18 / L24 / T202 / skipped 0 |

## SeqQA Note

The full DeepSeek standalone baseline used for this comparison includes DbQA,
FigQA, LitQA2, ProtocolQA, SuppQA, and TableQA. SeqQA was available only as a
smoke run with 20 records, so it is not included in the full standalone total.

## Biomni-Eval1 LabBench Subset Appendix

These are Biomni-Eval1 LabBench subset results. They are not merged into the
LabBench standalone benchmark score.

| Eval1 subset | Raw Qwen3.5 direct | Distilled Qwen3.5 direct | DeepSeek V4-Pro direct |
|---|---:|---:|---:|
| `lab_bench_dbqa` | 26.00% | 72.00% | 42.00% |
| `lab_bench_seqqa` | 6.00% | 50.00% | incomplete |

DeepSeek V4-Pro thinking mode produced empty `message.content` for Eval1
`lab_bench_seqqa` under the current direct-LLM API/runner configuration.
Completion tokens were consumed by reasoning and ended with
`finish_reason=length`. These runs are marked incomplete rather than counted as
model zero scores.

## Audit Notes

- Raw Qwen3.5 used model name `qwen35-raw`.
- Distilled Qwen3.5 used model name `qwen35-s1`.
- Local services used OpenAI-compatible vLLM endpoints.
- The local API key shown in examples is a placeholder for local development.
- Raw and distilled local services should not be kept loaded simultaneously on
  a memory-limited single GPU unless memory headroom is verified.

