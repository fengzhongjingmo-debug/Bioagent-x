# Reproducibility Scope

## Benchmarks

This work keeps two benchmark scopes separate:

- LabBench standalone benchmark
- Biomni-Eval1 LabBench subset

Standalone LabBench scores must not be directly merged into Biomni-Eval1's
433-task aggregate score.

## Inference Mode

The main reported comparison is direct LLM:

- Raw Qwen3.5 local direct LLM
- Distilled Qwen3.5 local direct LLM
- DeepSeek V4-Pro API direct LLM

A1/tool/MCP behavior is useful engineering context but is not mixed into the
direct-LLM benchmark tables.

## DeepSeek Eval1 SeqQA Note

DeepSeek V4-Pro thinking mode produced empty `message.content` for Eval1
`lab_bench_seqqa` under the current direct-LLM API/runner settings. These runs
are marked incomplete rather than counted as model zero scores.

This does not affect the already audited DeepSeek V4-Pro LabBench standalone
results.

