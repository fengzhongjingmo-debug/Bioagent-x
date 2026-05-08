from __future__ import annotations
import json
from pathlib import Path
from collections import Counter

ROOT = Path('$BIOAGENTX_ROOT')
OUT = ROOT / 'outputs' / 'distillation_pool_merged_20260503_v1'
OUT.mkdir(parents=True, exist_ok=True)

SYSTEM_DIRECT = (
    'You are a biomedical benchmark solver. Answer directly and return only the final '
    'benchmark answer in <solution>...</solution>. Do not use tools or fabricate evidence.'
)

def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8', errors='replace'))

def read_jsonl(path: Path):
    rows=[]
    if not path.exists():
        return rows
    with path.open('r', encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def add_meta(row, **meta):
    row=dict(row)
    md=dict(row.get('metadata') or {})
    md.update({k:v for k,v in meta.items() if v is not None})
    row['metadata']=md
    return row

def normalize_a1_row(row, benchmark, dataset, generation_mode, source_output_dir):
    row=dict(row)
    row['metadata']={
        **(row.get('metadata') or {}),
        'benchmark': benchmark,
        'dataset': dataset,
        'generation_mode': generation_mode,
        'teacher_model': 'deepseek-v4-pro',
        'source_output_dir': source_output_dir,
        'student_target': 'qwen3-30b-a3b-instruct-2507',
    }
    return row

def infer_labbench_dataset(task_id: str):
    if not task_id:
        return None
    parts=task_id.split('_')
    if len(parts) >= 2 and parts[0] == 'labbench':
        return parts[1]
    return None

def labbench_direct_sft(dataset: str, path: Path):
    rows=[]
    records = read_json(path) if path.exists() else []
    for rec in records:
        if rec.get('error') or float(rec.get('score') or 0.0) < 1.0:
            continue
        parsed=str(rec.get('parsed_answer') or '').strip()
        if not parsed:
            continue
        rows.append({
            'schema': 'sft_labbench_direct_answer_only',
            'record_id': f"{rec.get('record_id')}:sft",
            'task_id': f"labbench_{dataset}_{rec.get('index')}",
            'messages': [
                {'role':'system','content':SYSTEM_DIRECT},
                {'role':'user','content':rec.get('prompt','')},
                {'role':'assistant','content':f'<solution>{parsed}</solution>'},
            ],
            'metadata': {
                'benchmark': 'LAB-Bench',
                'dataset': dataset,
                'index': rec.get('index'),
                'generation_mode': 'direct_answer_only',
                'teacher_model': 'deepseek-v4-pro',
                'score': rec.get('score'),
                'expected_answer': rec.get('expected_answer'),
                'source_output_dir': str(path.parent),
                'student_target': 'qwen3-30b-a3b-instruct-2507',
            }
        })
    return rows

# Eval1 direct answer-only: old stable + new stratified, de-duped by task_id.
eval1_direct_sources = [
    ('eval1_all_no_seqqa_v1', ROOT/'outputs/biomni_eval1_direct_deepseek_all_no_seqqa_v1/sft_eval1_direct_answer_only_clean.jsonl'),
    ('eval1_stratified_100_v1', ROOT/'outputs/eval1_direct_deepseek_stratified_100_v1/sft_eval1_direct_answer_only_clean.jsonl'),
]
eval1_direct_by_task={}
eval1_direct_source_counts={}
for source_name, path in eval1_direct_sources:
    rows=read_jsonl(path)
    eval1_direct_source_counts[source_name]=len(rows)
    for row in rows:
        row=add_meta(row, benchmark='Biomni-Eval1', generation_mode='direct_answer_only', teacher_model='deepseek-v4-pro', source_output_dir=str(path.parent), source_name=source_name, student_target='qwen3-30b-a3b-instruct-2507')
        task_id=str(row.get('task_id') or row.get('record_id'))
        eval1_direct_by_task.setdefault(task_id, row)
eval1_direct=list(eval1_direct_by_task.values())

# LabBench solver SeqQA.
labbench_solver=[]
solver_path=ROOT/'outputs/seqqa_solver_distillation_v5/sft_labbench_seqqa_solver.jsonl'
for row in read_jsonl(solver_path):
    row=add_meta(row, benchmark='LAB-Bench', dataset='SeqQA', generation_mode='solver', teacher_model='deterministic_solver', source_output_dir=str(solver_path.parent), student_target='qwen3-30b-a3b-instruct-2507')
    labbench_solver.append(row)

# LabBench direct answer-only.
labbench_direct=[]
labbench_direct_counts={}
for dataset in ['ProtocolQA','SuppQA','LitQA2','TableQA','FigQA','DbQA']:
    path=ROOT/'outputs/labbench_direct_deepseek_answer_only_v1'/dataset/'results.json'
    rows=labbench_direct_sft(dataset, path)
    labbench_direct_counts[dataset]=len(rows)
    labbench_direct.extend(rows)

# A1 exports.
a1_runs=[
    ('eval1_a1_80_v1', 'Biomni-Eval1', None, ROOT/'outputs/eval1_a1_deepseek_teacher_v1'),
    ('labbench_protocolqa_a1_full_v1', 'LAB-Bench', 'ProtocolQA', ROOT/'outputs/labbench_a1_deepseek_teacher_protocolqa_full_v1'),
    ('labbench_slow_stopped_v1', 'LAB-Bench', None, ROOT/'outputs/labbench_a1_deepseek_teacher_v1'),
    ('labbench_cloning_stopped_v1', 'LAB-Bench', 'CloningScenarios', ROOT/'outputs/labbench_a1_deepseek_teacher_cloning_full_v1'),
]
eval1_a1_clean=[]; eval1_a1_solution=[]; labbench_a1_clean=[]; labbench_a1_solution=[]
a1_summary={}
for run_name, benchmark, dataset, root in a1_runs:
    clean_rows=read_jsonl(root/'distill_exports/clean_trace_sft.jsonl')
    sol_rows=read_jsonl(root/'distill_exports/solution_only_sft.jsonl')
    a1_summary[run_name]={'clean_trace_sft':len(clean_rows),'solution_only_sft':len(sol_rows),'root':str(root)}
    for row in clean_rows:
        ds=dataset or infer_labbench_dataset(str(row.get('task_id') or ''))
        norm=normalize_a1_row(row, benchmark, ds, 'a1_clean_trace', str(root))
        if benchmark == 'Biomni-Eval1':
            eval1_a1_clean.append(norm)
        else:
            labbench_a1_clean.append(norm)
    for row in sol_rows:
        ds=dataset or infer_labbench_dataset(str(row.get('task_id') or ''))
        norm=normalize_a1_row(row, benchmark, ds, 'a1_solution_only', str(root))
        if benchmark == 'Biomni-Eval1':
            eval1_a1_solution.append(norm)
        else:
            labbench_a1_solution.append(norm)

files={
    'eval1/direct_answer_only_sft.jsonl': eval1_direct,
    'eval1/a1_clean_trace_sft.jsonl': eval1_a1_clean,
    'eval1/a1_solution_only_sft.jsonl': eval1_a1_solution,
    'labbench/direct_answer_only_sft.jsonl': labbench_direct,
    'labbench/seqqa_solver_sft.jsonl': labbench_solver,
    'labbench/a1_clean_trace_sft.jsonl': labbench_a1_clean,
    'labbench/a1_solution_only_sft.jsonl': labbench_a1_solution,
}
for rel, rows in files.items():
    write_jsonl(OUT/rel, rows)

answer_only=eval1_direct + labbench_direct + labbench_solver
a1_clean=eval1_a1_clean + labbench_a1_clean
a1_solution=eval1_a1_solution + labbench_a1_solution
final_mixed=answer_only + a1_solution + a1_clean
write_jsonl(OUT/'merged_answer_only_sft.jsonl', answer_only)
write_jsonl(OUT/'merged_a1_solution_only_sft.jsonl', a1_solution)
write_jsonl(OUT/'merged_a1_clean_trace_sft.jsonl', a1_clean)
write_jsonl(OUT/'merged_all_sft.jsonl', final_mixed)

def count_by(rows, key):
    c=Counter()
    for r in rows:
        md=r.get('metadata') or {}
        val=md.get(key) or r.get(key) or 'NA'
        c[str(val)] += 1
    return dict(c)

summary={
    'output_dir': str(OUT),
    'student_target': 'qwen3-30b-a3b-instruct-2507',
    'teacher_model': 'deepseek-v4-pro except deterministic SeqQA solver',
    'files': {rel: len(rows) for rel, rows in files.items()},
    'merged_files': {
        'merged_answer_only_sft.jsonl': len(answer_only),
        'merged_a1_solution_only_sft.jsonl': len(a1_solution),
        'merged_a1_clean_trace_sft.jsonl': len(a1_clean),
        'merged_all_sft.jsonl': len(final_mixed),
    },
    'source_counts': {
        'eval1_direct_sources_before_dedupe': eval1_direct_source_counts,
        'eval1_direct_after_task_id_dedupe': len(eval1_direct),
        'labbench_direct_correct_by_dataset': labbench_direct_counts,
        'labbench_solver': len(labbench_solver),
        'a1_exports': a1_summary,
    },
    'breakdown': {
        'merged_all_by_benchmark': count_by(final_mixed, 'benchmark'),
        'merged_all_by_generation_mode': count_by(final_mixed, 'generation_mode'),
        'labbench_direct_by_dataset': count_by(labbench_direct, 'dataset'),
        'labbench_a1_clean_by_dataset': count_by(labbench_a1_clean, 'dataset'),
        'labbench_a1_solution_by_dataset': count_by(labbench_a1_solution, 'dataset'),
    },
    'notes': [
        'Eval1 direct answer-only old all-no-SeqQA and new stratified_100 were de-duplicated by task_id, preferring earlier stable rows.',
        'A1 rejected records are not included; only exported clean_trace_sft and solution_only_sft are merged.',
        'CloningScenarios A1 full was stopped but its 2 clean traces are included.',
    ],
}
write_json(OUT/'summary.json', summary)

md=[]
md.append('# Distillation Pool Merged 2026-05-03 v1\n')
md.append(f'Output dir: `{OUT}`\n')
md.append('\n## Files\n')
for rel, n in summary['files'].items():
    md.append(f'- `{rel}`: {n}\n')
md.append('\n## Merged Files\n')
for rel, n in summary['merged_files'].items():
    md.append(f'- `{rel}`: {n}\n')
md.append('\n## LabBench Direct Correct By Dataset\n')
for k, v in labbench_direct_counts.items():
    md.append(f'- {k}: {v}\n')
md.append('\n## A1 Exports\n')
for k, v in a1_summary.items():
    md.append(f'- {k}: clean_trace={v["clean_trace_sft"]}, solution_only={v["solution_only_sft"]}\n')
(OUT/'SUMMARY.md').write_text(''.join(md), encoding='utf-8')

print(json.dumps(summary, ensure_ascii=False, indent=2))