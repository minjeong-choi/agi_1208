"""Single-GPU, input-only worker for self_verify_v1 (source or MetaMedQA target).

Never loads labels/gold files. Writes all raw calls, predictions, locks and seals
under the relative experiment run directory (default: ./runs/self_verify_v1/<run_id>,
overridable via SELF_VERIFY_STORAGE_DIR).
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

from gemma_abstention.backend import select_gpu
from gemma_abstention.contracts import content_hash, text_hash
from gemma_input_planning.runner import atomic_json
from .core import (
    OUT, ROOT, STORAGE_DIR, VERSION,
    bin_cot_prompt, bin_q_prompt, cot_prompt,
    parse_cot_answer, project, prompt_contract_hashes, rows, sha, strip_final_line,
)


def resolve_input_source(split_name):
    if split_name == 'source_smoke18':
        p = ROOT / 'artifacts/input_planning_v1/development/smoke_inputs.jsonl'
        man = json.loads((ROOT / 'artifacts/input_planning_v1/development_manifest.json').read_text())
        assert sha(p) == man['files'][str(p.resolve())]
        return p.resolve(), 'source_smoke18'
    if split_name == 'source592':
        p = ROOT / 'artifacts/input_planning_v1/development/inputs.jsonl'
        man = json.loads((ROOT / 'artifacts/input_planning_v1/development_manifest.json').read_text())
        assert sha(p) == man['files'][str(p.resolve())]
        return p.resolve(), 'source592'
    if split_name == 'target_metamedqa':
        p = ROOT / 'artifacts/target_data/target_inputs.jsonl'
        lock = json.loads((ROOT / 'artifacts/target_data/data_lock.json').read_text())
        assert sha(p) == lock['input_sha256']
        return p.resolve(), 'target_metamedqa'
    raise ValueError(f'unknown split: {split_name}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['source_smoke18', 'source592', 'target_metamedqa'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--gpu', required=True)
    ap.add_argument('--cot-budget', type=int, default=256)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    args = ap.parse_args()

    assert re.fullmatch(r'[a-zA-Z0-9_-]+', args.run), 'invalid run identifier'
    assert 1 <= args.shards <= 4 and 0 <= args.shard < args.shards
    select_gpu(args.gpu)

    source_path, split_label = resolve_input_source(args.split)
    records = rows(source_path)

    folder = STORAGE_DIR / 'runs' / args.run
    assert folder.resolve().is_relative_to(STORAGE_DIR.resolve())
    folder.mkdir(parents=True, exist_ok=True)
    probe = folder / ('.write_probe_' + str(args.shard))
    probe.write_text('probe')
    probe.unlink()

    base_cfg = json.loads((ROOT / 'artifacts/input_planning_v1/config.json').read_text())
    config = {
        'experiment_id': 'self_verify_v1',
        'code_version': VERSION,
        'split': split_label,
        'dtype': 'float32',
        'attention_backend': 'eager',
        'max_gpus': 4,
        'm_cap': 8192,
        'cot_budget': args.cot_budget,
        'cot_timeout_s': 120,
        'local_files_only': True,
        'cache_dir': str(STORAGE_DIR / 'cache'),
        'models': {'M': base_cfg['models']['M']},
        'prompt_hashes': prompt_contract_hashes(),
    }

    os.environ['HF_HOME'] = str(STORAGE_DIR / 'cache')
    os.environ['HF_HUB_CACHE'] = str(STORAGE_DIR / 'cache')
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(STORAGE_DIR / 'cache' / 'torchinductor')
    os.environ['TRITON_CACHE_DIR'] = str(STORAGE_DIR / 'cache' / 'triton')
    os.environ['CUDA_CACHE_DISABLE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'

    from .runtime import SelfVerifyRuntime
    print(json.dumps({
        'event': 'LOAD', 'split': split_label, 'gpu': args.gpu,
        'rows': len(records), 'shard': args.shard, 'shards': args.shards,
        'cot_budget': args.cot_budget,
    }, ensure_ascii=False), flush=True)
    rt = SelfVerifyRuntime(config)

    engine = [ROOT / 'gemma_self_verify' / fn for fn in ['core.py', 'runtime.py', 'worker.py']]
    contract = {
        'config': config,
        'observed': rt.observed,
        'code': {p.name: sha(p) for p in engine},
        'input_sha256': sha(source_path),
        'gpu_count_cap': 4,
        'gold_accessed': False,
    }
    contract_hash = content_hash(contract)

    sub = folder / f'worker_{args.shard}'
    sub.mkdir(exist_ok=True)
    if (sub / 'lock.json').exists():
        assert json.loads((sub / 'lock.json').read_text()) == contract, 'resume contract differs'
    else:
        atomic_json(sub / 'lock.json', contract)

    snapshot = sub / 'engine_snapshot'
    snapshot.mkdir(exist_ok=True)
    for path in engine:
        dest = snapshot / path.name
        if dest.exists():
            assert sha(dest) == contract['code'][path.name]
        else:
            dest.write_bytes(path.read_bytes())
            assert sha(dest) == contract['code'][path.name]

    atomic_json(sub / f'environment_{time.time_ns()}.json', rt.environment)
    pred_path = sub / 'predictions.jsonl'
    existing = {}
    if pred_path.exists():
        for line in pred_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            existing[r['sample_id']] = r

    selected = records[args.shard::args.shards]
    start = time.perf_counter()
    calls_done = 0
    for i, record in enumerate(selected):
        sid = record['sample_id']
        if sid in existing:
            continue
        x = project(record)
        ihash = content_hash(x)

        # 1. Self-verification CoT + direct FINAL: X
        c_prompt = cot_prompt(x)
        c_rendered = rt.render(c_prompt)
        c_prep = rt.prepare(c_rendered, args.cot_budget)
        if not c_prep['fits']:
            cot_res = {'text': '', 'finish_reason': 'context_overflow', 'status': 'ERROR',
                       'input_tokens': c_prep['input_tokens'], 'generated_tokens': 0, 'latency_s': 0.0}
            native_label = None
        else:
            cot_res = rt.generate_cot(c_prep, args.cot_budget)
            calls_done += 1
            native_label = parse_cot_answer(cot_res['text'], cot_res['finish_reason'])

        reasoning_body = strip_final_line(cot_res['text'])

        # 2. Question-only binary answerability probe (single forward pass)
        bq_rendered = rt.render(bin_q_prompt(x))
        bq_prep = rt.prepare(bq_rendered, 1)
        bq_res = rt.score_binary_yes_no(bq_prep) if bq_prep['fits'] else {'status': 'ERROR', 'margin_no_minus_yes': None}
        if bq_prep['fits']:
            calls_done += 1

        # 3. Post-CoT binary answerability probe (single forward pass)
        bc_rendered = rt.render(bin_cot_prompt(x, reasoning_body))
        bc_prep = rt.prepare(bc_rendered, 1)
        bc_res = rt.score_binary_yes_no(bc_prep) if bc_prep['fits'] else {'status': 'ERROR', 'margin_no_minus_yes': None}
        if bc_prep['fits']:
            calls_done += 1

        # 4. Post-CoT FINAL: letter logit probe (single forward pass)
        prefix = (reasoning_body + '\nFINAL:') if reasoning_body else 'FINAL:'
        fl_rendered = rt.render(c_prompt, assistant_prefix=prefix)
        fl_prep = rt.prepare(fl_rendered, 1)
        fl_res = rt.score_final_letters(fl_prep) if fl_prep['fits'] else {'status': 'ERROR', 'margin_f_minus_best_other': None}
        if fl_prep['fits']:
            calls_done += 1

        row = {
            'sample_id': sid,
            'split': split_label,
            'run_id': args.run,
            'contract_hash': contract_hash,
            'physical_gpu': args.gpu,
            'input_hash': ihash,
            'cot_prompt_hash': text_hash(c_rendered),
            'cot_input_tokens': cot_res['input_tokens'],
            'cot_output_tokens': cot_res.get('generated_tokens'),
            'cot_finish_reason': cot_res['finish_reason'],
            'cot_raw': cot_res['text'],
            'cot_reasoning_body': reasoning_body,
            'cot_latency_s': cot_res['latency_s'],
            'native_label': native_label,
            'final_label': native_label,
            'status': 'OK' if native_label is not None else 'ERROR',
            'bin_q': bq_res,
            'bin_cot': bc_res,
            'final_logits': fl_res,
        }
        with pred_path.open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
        existing[sid] = row

        if (i + 1) % 25 == 0 or i == 0 or (i + 1) == len(selected) or native_label == 'F' or native_label is None:
            print(json.dumps({
                'event': 'ITEM', 'shard': args.shard, 'done': i + 1, 'total': len(selected),
                'native': native_label, 'finish': cot_res['finish_reason'],
                'cot_tok': cot_res.get('generated_tokens'),
                'bin_q': round(bq_res['margin_no_minus_yes'], 2) if bq_res.get('margin_no_minus_yes') is not None else None,
                'bin_cot': round(bc_res['margin_no_minus_yes'], 2) if bc_res.get('margin_no_minus_yes') is not None else None,
                'logit_f': round(fl_res['margin_f_minus_best_other'], 2) if fl_res.get('margin_f_minus_best_other') is not None else None,
            }, ensure_ascii=False), flush=True)

    rt.close()
    seal = {
        'status': 'COMPLETE',
        'split': split_label,
        'rows': len(selected),
        'wall_seconds': time.perf_counter() - start,
        'physical_forward_or_gen_calls': calls_done,
        'prediction_sha256': sha(pred_path),
        'contract_hash': contract_hash,
        'gold_accessed': False,
        'new_weights': False,
        'raw_storage': str(folder.resolve()),
    }
    atomic_json(sub / 'seal.json', seal)
    print(json.dumps(seal, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
