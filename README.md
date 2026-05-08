<p align="center">
  <img src="./assets/bioagent-x-logo.png" alt="BioAgent-X Logo" width="500px" />
</p>

<p align="center">
  <strong>BioAgent-X</strong><br>
  Modified Biomni source code, biomedical skills, MCP integration notes, and reproducible direct-LLM benchmark scripts.
</p>

# BioAgent-X

BioAgent-X is an independent downstream package built on
[Biomni](https://github.com/snap-stanford/Biomni). This repository includes the
modified Biomni codebase directly; you do **not** need to clone upstream Biomni
separately.

The main released comparison is **direct LLM** evaluation. A1/tool/MCP behavior
is kept as engineering context and is not mixed into the direct-LLM scores.

## What's Included

- Modified Biomni source code: `biomni/`, `biomni_env/`, `tutorials/`, `figs/`
- Biomedical know-how skill files under `biomni/know_how/`
- MCP integration examples and enable/disable notes
- Local Raw Qwen3.5 9B and distilled Qwen3.5 9B LoRA serving helpers
- OpenAI-compatible direct-LLM benchmark runners
- LabBench standalone and Biomni-Eval1 direct-LLM reproducibility scripts
- English benchmark report under `reports/`

Large model weights, private data, raw outputs, logs, caches, `.env`, and local
runtime folders are intentionally excluded from GitHub.

## Quick Start

```bash
git clone <repo-url>
cd BioAgent-X

# Follow biomni_env/README.md for the complete environment setup.
conda activate biomni_e1
pip install -e .
```

Configure credentials with `.env`:

```bash
cp .env.example .env
```

Or export only the values needed by a run:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
export LLM_SOURCE="OpenAI"
export BIOMNI_DATA_PATH=/path/to/biomni/data
```

Minimal Biomni smoke test:

```python
from biomni.agent import A1

agent = A1(
    path="./data",
    llm="claude-sonnet-4-20250514",
    expected_data_lake_files=[],
)
agent.go("Plan a CRISPR screen to identify genes regulating T cell exhaustion.")
```

## Repository Layout

```text
assets/        BioAgent-X logo assets
biomni/        Modified Biomni package
biomni_env/    Environment setup files
docs/          Reproducibility and integration notes
reports/       Benchmark report
scripts/       Direct-LLM, vLLM, and artifact helper scripts
tutorials/     Biomni examples
```

## Model Setup

BioAgent-X benchmark runners use OpenAI-compatible `/v1/chat/completions`
endpoints. Local vLLM services and remote API providers therefore share the
same runner interface.

Common local variables:

```bash
export BIOAGENTX_ROOT=/path/to/BioAgent-X
export BIOAGENTX_OUTPUT_DIR="$BIOAGENTX_ROOT/outputs"
export MODEL_ROOT=/path/to/models
export QWEN35_BASE_MODEL="$MODEL_ROOT/Qwen3.5-9B"
export QWEN35_LORA_ADAPTER="$BIOAGENTX_OUTPUT_DIR/qwen35_9b_lora_answer_only_v1"
export VLLM_CONDA_ENV=/path/to/miniconda3/envs/vllm_qwen
```

Download the Qwen3.5 base model:

```bash
MODEL_ID=Qwen/Qwen3.5-9B \
TARGET_DIR="$QWEN35_BASE_MODEL" \
bash scripts/download_qwen35_base_model.sh
```

Download the BioAgent-X distilled model artifact from Hugging Face:

```bash
pip install -U huggingface_hub

huggingface-cli download fengzhongjingmo/Bioagent-X \
  --local-dir "$QWEN35_LORA_ADAPTER" \
  --local-dir-use-symlinks False
```

Hugging Face model page:
[`fengzhongjingmo/Bioagent-X`](https://huggingface.co/fengzhongjingmo/Bioagent-X)

Start local Raw Qwen3.5 9B on port `8011`:

```bash
OUT_DIR="$BIOAGENTX_OUTPUT_DIR/vllm_raw_8011" \
bash scripts/launch_a0_vllm_background.sh
```

Start local distilled Qwen3.5 9B LoRA on port `8012`:

```bash
OUT_DIR="$BIOAGENTX_OUTPUT_DIR/vllm_distilled_8012" \
bash scripts/launch_a1_vllm_lora_background.sh
```

Distilled model ready check:

```bash
curl -fsS -H "Authorization: Bearer local_key" \
  http://127.0.0.1:8012/v1/models
```

Connect the distilled local model to the BioAgent-X agent:

```python
from biomni.agent import A1

agent = A1(
    path="./data",
    llm="qwen35-s1",
    source="Custom",
    base_url="http://127.0.0.1:8012/v1",
    api_key="local_key",
    expected_data_lake_files=[],
)

agent.go("Plan a CRISPR screen to identify genes regulating T cell exhaustion.")
```

The same settings can also be exported for scripts or notebooks:

```bash
export BIOMNI_LLM=qwen35-s1
export BIOMNI_SOURCE=Custom
export BIOMNI_CUSTOM_BASE_URL=http://127.0.0.1:8012/v1
export BIOMNI_CUSTOM_API_KEY=local_key
```

For model artifact policy and Hugging Face release layout, see
[`docs/model_artifacts.md`](docs/model_artifacts.md).

## Benchmark Reproduction

This repository keeps benchmark scopes separate:

- **LabBench standalone**: LabBench data and standalone scoring.
- **Biomni-Eval1 LabBench subset**: Biomni-Eval1 evaluator-style scoring.
- **Direct LLM only**: no A1/tool/MCP results are included in the reported
  direct-LLM tables.

Run one LabBench standalone subset:

```bash
python scripts/run_labbench_direct_score.py \
  --dataset DbQA \
  --model qwen35-s1 \
  --base-url http://127.0.0.1:8012/v1 \
  --api-key local_key \
  --workers 2 \
  --output-dir "$BIOAGENTX_OUTPUT_DIR/labbench_direct_qwen35_distilled/DbQA"
```

Run Biomni-Eval1 direct LLM:

```bash
python scripts/run_biomni_eval1_direct_score.py \
  --model qwen35-s1 \
  --base-url http://127.0.0.1:8012/v1 \
  --api-key local_key \
  --workers 2 \
  --output-dir "$BIOAGENTX_OUTPUT_DIR/eval1_direct_qwen35_distilled"
```

DeepSeek V4-Pro API runs use the same OpenAI-compatible runner by setting
`--model`, `--base-url`, and `--api-key` for the remote provider.

## Results

LabBench standalone report:
[`reports/labbench_standalone_qwen35_vs_deepseek_v4pro_report_en.md`](reports/labbench_standalone_qwen35_vs_deepseek_v4pro_report_en.md)

Biomni-Eval1 direct-LLM report:
[`reports/biomni_eval1_direct_llm_report_en.md`](reports/biomni_eval1_direct_llm_report_en.md)

LabBench standalone direct-LLM summary:

| Model | Macro mean | Micro mean | Errors |
|---|---:|---:|---:|
| Raw Qwen3.5 local | 25.76% | 25.19% | 0 |
| Distilled Qwen3.5 local | 47.97% | 51.24% | 1 |
| DeepSeek V4-Pro API | 34.21% | 36.13% | 1 |

LabBench standalone subset means:

| Subset | Raw | Distilled | DeepSeek V4-Pro |
|---|---:|---:|---:|
| DbQA | 25.96% | 62.81% | 43.27% |
| FigQA | 13.81% | 33.15% | 18.78% |
| LitQA2 | 33.17% | 50.75% | 47.74% |
| ProtocolQA | 37.96% | 61.11% | 48.15% |
| SuppQA | 23.17% | 40.24% | 24.39% |
| TableQA | 20.49% | 39.75% | 22.95% |

Biomni-Eval1 433-task direct-LLM summary:

| System | Model/service | Records | Scored | Missing | Mean score | Status |
|---|---|---:|---:|---:|---:|---|
| Raw Qwen3.5 local | `qwen35-raw` / `8011` | 433 | 433 | 0 | 28.18% | complete |
| Distilled Qwen3.5 local | `qwen35-s1` / `8012` | 433 | 433 | 0 | 48.96% | complete |
| DeepSeek V4-Pro API | thinking mode | 383 | 383 | 50 | N/A | incomplete |

Local distillation gain on the full 433-task Eval1 run:

- Raw Qwen3.5: 28.18%
- Distilled Qwen3.5: 48.96%
- Absolute gain: +20.79 pp
- Relative gain: +73.8%
- Per-question comparison: distilled wins 101, loses 11, ties 321

Biomni-Eval1 task breakdown:

| Eval1 task | Raw | Distilled | DeepSeek V4-Pro |
|---|---:|---:|---:|
| `crispr_delivery` | 10.00% | 30.00% | 30.00% |
| `gwas_causal_gene_gwas_catalog` | 46.00% | 62.00% | 54.00% |
| `gwas_causal_gene_opentargets` | 64.00% | 80.00% | 78.00% |
| `gwas_causal_gene_pharmaprojects` | 56.00% | 80.00% | 74.00% |
| `gwas_variant_prioritization` | 9.30% | 20.93% | 20.93% |
| `lab_bench_dbqa` | 26.00% | 72.00% | 42.00% |
| `lab_bench_seqqa` | 6.00% | 50.00% | incomplete |
| `patient_gene_detection` | 0.00% | 10.00% | 4.00% |
| `rare_disease_diagnosis` | 0.00% | 0.00% | 40.00% |
| `screen_gene_retrieval` | 36.00% | 46.00% | 50.00% |

DeepSeek V4-Pro `lab_bench_seqqa` is marked incomplete because the current
direct-LLM API/runner returned empty output. It is not counted as a model zero
score.

## Documentation

- [`docs/biomedical_skills.md`](docs/biomedical_skills.md): biomedical know-how
  files and enable/disable behavior
- [`docs/mcp_integration.md`](docs/mcp_integration.md): MCP integration notes
- [`docs/model_artifacts.md`](docs/model_artifacts.md): model artifact release
  policy
- [`docs/reproducibility_scope.md`](docs/reproducibility_scope.md): benchmark
  scope and scoring boundaries

## Limitations

- BioAgent-X is independent and is not the official Biomni project.
- Local benchmark runners are custom reproducibility wrappers, not official
  LabBench or Biomni runners.
- Public model release must respect base model licenses, training data rights,
  teacher-output terms, and benchmark data restrictions.
- Biomedical outputs may be wrong and require expert review before any
  high-risk use.

## Citation and Acknowledgements

BioAgent-X builds on Biomni, Biomni-Eval1, LabBench, Qwen/Qwen3.5-9B, vLLM,
PEFT/LoRA, and DeepSeek V4-Pro API evaluations. Please cite the corresponding
upstream projects and papers when using this package.
