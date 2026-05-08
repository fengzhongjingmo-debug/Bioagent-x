from __future__ import annotations
import json
import shutil
from pathlib import Path

ROOT = Path('$BIOAGENTX_ROOT')
POOL = ROOT / 'outputs' / 'distillation_pool_merged_20260503_v1'
OUT = ROOT / 'outputs' / 'qwen35_9b_training_pack_v1'
DATA = OUT / 'data'
CFG = OUT / 'configs'
DATA.mkdir(parents=True, exist_ok=True)
CFG.mkdir(parents=True, exist_ok=True)

src_answer = POOL / 'merged_answer_only_sft.jsonl'
src_mixed = POOL / 'merged_all_sft.jsonl'
answer = DATA / 'biomni_answer_only_v1.jsonl'
mixed = DATA / 'biomni_mixed_v1.jsonl'
shutil.copy2(src_answer, answer)
shutil.copy2(src_mixed, mixed)

# LLaMA-Factory ShareGPT/messages dataset metadata. If your installed version expects
# conversations/from/value, convert later; this messages role/content format is preserved.
dataset_info = {
    'biomni_answer_only_v1': {
        'file_name': 'biomni_answer_only_v1.jsonl',
        'formatting': 'sharegpt',
        'columns': {'messages': 'messages'},
        'tags': {
            'role_tag': 'role',
            'content_tag': 'content',
            'user_tag': 'user',
            'assistant_tag': 'assistant',
            'system_tag': 'system'
        }
    },
    'biomni_mixed_v1': {
        'file_name': 'biomni_mixed_v1.jsonl',
        'formatting': 'sharegpt',
        'columns': {'messages': 'messages'},
        'tags': {
            'role_tag': 'role',
            'content_tag': 'content',
            'user_tag': 'user',
            'assistant_tag': 'assistant',
            'system_tag': 'system'
        }
    }
}
(DATA / 'dataset_info.json').write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

base_yaml = '''### model
model_name_or_path: Qwen/Qwen3.5-9B
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_target: all
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05

### dataset
dataset_dir: {dataset_dir}
dataset: {dataset_name}
template: qwen3
cutoff_len: 4096
max_samples: 100000
overwrite_cache: true
preprocessing_num_workers: 4

### output
output_dir: {output_dir}
logging_steps: 5
save_steps: 50
plot_loss: true
overwrite_output_dir: true
save_only_model: false

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
ddp_timeout: 180000000

### qlora
quantization_bit: 4

### eval
val_size: 0.05
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 50

### misc
report_to: none
'''

configs = {
    'qwen35_9b_answer_only_qlora.yaml': ('biomni_answer_only_v1', '$BIOAGENTX_ROOT/outputs/qwen35_9b_lora_answer_only_v1'),
    'qwen35_9b_mixed_qlora.yaml': ('biomni_mixed_v1', '$BIOAGENTX_ROOT/outputs/qwen35_9b_lora_mixed_v1'),
}
for name, (dataset_name, output_dir) in configs.items():
    (CFG / name).write_text(base_yaml.format(dataset_dir=str(DATA), dataset_name=dataset_name, output_dir=output_dir), encoding='utf-8')

# A small stats file.
def count_lines(path: Path) -> int:
    return sum(1 for _ in path.open('r', encoding='utf-8', errors='replace'))
summary = {
    'pack_dir': str(OUT),
    'source_pool': str(POOL),
    'model_recommendation': 'Qwen/Qwen3.5-9B with 4-bit QLoRA first; Qwen3-8B as fallback.',
    'datasets': {
        'biomni_answer_only_v1': {'path': str(answer), 'records': count_lines(answer)},
        'biomni_mixed_v1': {'path': str(mixed), 'records': count_lines(mixed)},
    },
    'configs': {name: str(CFG / name) for name in configs},
    'notes': [
        'Train answer-only first as the low-noise baseline.',
        'Train mixed second to test whether A1 solution/trace adds value.',
        'If LLaMA-Factory reports an unknown template for qwen3, try template: qwen.',
        'If OOM occurs on 32GB VRAM, keep quantization_bit: 4, reduce cutoff_len to 3072 or 2048, and keep per_device_train_batch_size: 1.'
    ]
}
(OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

readme = f'''# Qwen3.5-9B Biomni Distillation Training Pack v1

Pack directory: `{OUT}`

## Data

- `data/biomni_answer_only_v1.jsonl`: {summary['datasets']['biomni_answer_only_v1']['records']} records
- `data/biomni_mixed_v1.jsonl`: {summary['datasets']['biomni_mixed_v1']['records']} records
- `data/dataset_info.json`: LLaMA-Factory dataset metadata

## Recommended Order

1. Train answer-only LoRA:

```bash
llamafactory-cli train {CFG / 'qwen35_9b_answer_only_qlora.yaml'}
```

2. Train mixed LoRA:

```bash
llamafactory-cli train {CFG / 'qwen35_9b_mixed_qlora.yaml'}
```

## Notes

- Use QLoRA first on a 32GB GPU.
- Start with `cutoff_len: 4096`; reduce to 3072/2048 if OOM.
- If your LLaMA-Factory version does not recognize `template: qwen3`, change it to `template: qwen`.
- Do not merge adapters until direct eval confirms improvement.
'''
(OUT / 'README.md').write_text(readme, encoding='utf-8')

print(json.dumps(summary, ensure_ascii=False, indent=2))