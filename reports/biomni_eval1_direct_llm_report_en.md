# Biomni-Eval1 Direct-LLM Comparison

This report summarizes the audited Biomni-Eval1 direct-LLM runs.

## Scope

- Benchmark/evaluator: `Biomni-Eval1`.
- Scoring uses `biomni.eval.BiomniEval1.evaluate(...)` or an equivalent local wrapper.
- All systems are direct LLM runs, not A1/tool/MCP runs.
- The local runner is a custom reproducibility wrapper, not an official Biomni runner.
- LabBench standalone benchmark scores are reported separately and must not be merged into Biomni-Eval1.

## 433-Task Summary

| System | Model/service | Records | Scored | Missing | Mean score | Status |
|---|---|---:|---:|---:|---:|---|
| Raw Qwen3.5 local | `qwen35-raw` / `http://127.0.0.1:8011/v1` | 433 | 433 | 0 | 28.18% | complete |
| Distilled Qwen3.5 local | `qwen35-s1` / `http://127.0.0.1:8012/v1` | 433 | 433 | 0 | 48.96% | complete |
| DeepSeek V4-Pro API teacher | thinking mode | 383 | 383 | 50 | N/A | incomplete: missing `lab_bench_seqqa` |

DeepSeek V4-Pro is not assigned a formal 433-task mean because `lab_bench_seqqa`
was incomplete under the current direct-LLM API/runner setting.

## Local Distillation Gain

On the full 433-task Eval1 run:

- Raw Qwen3.5: 28.18%
- Distilled Qwen3.5: 48.96%
- Absolute gain: +20.79 pp
- Relative gain: +73.8%
- Per-question comparison: distilled wins 101, loses 11, ties 321

## SeqQA Coverage

| System | SeqQA records | Empty final answer | Empty parsed answer | SeqQA mean score |
|---|---:|---:|---:|---:|
| Raw Qwen3.5 local | 50 | 0 | 0 | 6.00% |
| Distilled Qwen3.5 local | 50 | 0 | 0 | 50.00% |
| DeepSeek V4-Pro API teacher | 0 valid / 50 expected | N/A | N/A | N/A |

DeepSeek V4-Pro thinking mode produced empty `message.content` for Eval1
`lab_bench_seqqa`. These runs are marked incomplete rather than counted as
model zero scores.

## 383-Task Common Set

The 383-task common set excludes `lab_bench_seqqa` and is provided only as an
auxiliary comparison.

| System | Records | Mean score |
|---|---:|---:|
| Raw Qwen3.5 local | 383 | 31.07% |
| Distilled Qwen3.5 local | 383 | 48.83% |
| DeepSeek V4-Pro API teacher | 383 | 45.69% |

Common-set differences:

- Distilled - Raw: +17.75 pp
- Teacher - Raw: +14.62 pp
- Distilled - Teacher: +3.13 pp
- Distilled vs Teacher per-question comparison: wins 34, loses 22, ties 327

If the 50 missing DeepSeek SeqQA records are treated as an evaluation-failure
lower bound, DeepSeek's 433-denominator lower bound is 40.42%. This number is
not reported as a model capability score.

## Task Breakdown

| Task | Raw n | Raw | Distilled n | Distilled | Teacher n | Teacher | Distilled - Raw | Distilled - Teacher | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `crispr_delivery` | 10 | 10.00% | 10 | 30.00% | 10 | 30.00% | +20.00 pp | +0.00 pp | Distilled improves over raw and matches teacher. |
| `gwas_causal_gene_gwas_catalog` | 50 | 46.00% | 50 | 62.00% | 50 | 54.00% | +16.00 pp | +8.00 pp | Distilled improves over raw and teacher. |
| `gwas_causal_gene_opentargets` | 50 | 64.00% | 50 | 80.00% | 50 | 78.00% | +16.00 pp | +2.00 pp | Distilled improves over raw and teacher. |
| `gwas_causal_gene_pharmaprojects` | 50 | 56.00% | 50 | 80.00% | 50 | 74.00% | +24.00 pp | +6.00 pp | Distilled improves over raw and teacher. |
| `gwas_variant_prioritization` | 43 | 9.30% | 43 | 20.93% | 43 | 20.93% | +11.63 pp | +0.00 pp | Distilled improves over raw and matches teacher. |
| `lab_bench_dbqa` | 50 | 26.00% | 50 | 72.00% | 50 | 42.00% | +46.00 pp | +30.00 pp | Distilled improves over raw and teacher. |
| `lab_bench_seqqa` | 50 | 6.00% | 50 | 50.00% | 0 | N/A | +44.00 pp | N/A | DeepSeek teacher missing; distilled improves over raw. |
| `patient_gene_detection` | 50 | 0.00% | 50 | 10.00% | 50 | 4.00% | +10.00 pp | +6.00 pp | Distilled improves over raw and teacher. |
| `rare_disease_diagnosis` | 30 | 0.00% | 30 | 0.00% | 30 | 40.00% | +0.00 pp | -40.00 pp | Distilled ties raw and trails teacher. |
| `screen_gene_retrieval` | 50 | 36.00% | 50 | 46.00% | 50 | 50.00% | +10.00 pp | -4.00 pp | Distilled improves over raw but trails teacher. |

`Distilled - Teacher` is interpretable only for tasks covered by the teacher
run. It is not computed for `lab_bench_seqqa`.
