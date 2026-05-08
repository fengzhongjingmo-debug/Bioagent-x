# Model Artifact Policy

## Recommended Release Layout

Use GitHub for reproducibility files and Hugging Face for model artifacts.

### GitHub

Store:

- scripts
- configs
- benchmark reports
- audit notes
- model card templates
- download/upload helpers

Do not store:

- base model weights
- merged full model weights
- LoRA `.safetensors` files
- raw API logs containing private tokens
- private benchmark datasets

### Hugging Face

Recommended model repositories:

- `biomni-qwen35-9b-s1-lora`
  - LoRA adapter
  - `library_name: peft`
  - `base_model_relation: adapter`
- `biomni-qwen35-9b-s1-merged`
  - Optional merged full-weight model
  - `library_name: transformers`
  - `base_model_relation: finetune`

For Qwen/Qwen3.5-9B-derived artifacts, use `apache-2.0` only if the base model,
training data, teacher outputs, and downstream distribution rights are all
compatible with public release.

## Local Paths Used During This Work

- Base model: `$QWEN35_BASE_MODEL`
- LoRA adapter: `$QWEN35_LORA_ADAPTER`
- Raw Qwen3.5 LabBench standalone output:
  `$BIOAGENTX_OUTPUT_DIR/labbench_direct_qwen35_raw_answer_only_full_v1`
- Distilled Qwen3.5 LabBench standalone output:
  `$BIOAGENTX_OUTPUT_DIR/labbench_direct_qwen35_distilled_s1_answer_only_full_v1`
- DeepSeek V4-Pro LabBench standalone output:
  `$BIOAGENTX_OUTPUT_DIR/labbench_direct_deepseek_answer_only_v1`
