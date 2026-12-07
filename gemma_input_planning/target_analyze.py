"""Post-seal official MetaMedQA target analysis and paired bootstrap comparison."""
import argparse
import json
from collections import Counter
from pathlib import Path

from gemma_abstention.contracts import content_hash
from gemma_abstention.evaluation import evaluate, paired_comparison, unknown_recall_improvement
from .prepare import OUT, ROOT, rows, sha
from .runner import atomic_json

TARGET_DIR = ROOT / 'artifacts/target_data'
TARGET_GOLD = TARGET_DIR / 'target_gold.jsonl'
TARGET_INPUTS = TARGET_DIR / 'target_inputs.jsonl'
TARGET_LOCK = TARGET_DIR / 'data_lock.json'
HIST_RUN = ROOT / 'artifacts/target_run'


def fmt_rate(m):
    if m['value'] is None:
        return f"{m['numerator']}/0 (미정의)"
    return f"{m['numerator']}/{m['denominator']} ({100 * m['value']:.2f}%)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--bootstrap-iterations', type=int, default=10000)
    ap.add_argument('--bootstrap-seed', type=int, default=20261205)
    args = ap.parse_args()

    folder = Path(args.run_dir)
    workers = sorted(folder.glob('worker_*'))
    assert workers, 'no workers found'

    data_lock = json.loads(TARGET_LOCK.read_text())
    assert sha(TARGET_GOLD) == data_lock['gold_sha256'], 'target_gold.jsonl sha256 mismatch'
    assert sha(TARGET_INPUTS) == data_lock['input_sha256'], 'target_inputs.jsonl sha256 mismatch'

    preds = []
    calls = {}
    contract_hashes = set()
    worker_summaries = []
    for sub in workers:
        seal = json.loads((sub / 'seal.json').read_text())
        lock = json.loads((sub / 'lock.json').read_text())
        assert seal['status'] == 'COMPLETE', f'{sub.name} incomplete'
        assert sha(sub / 'predictions.jsonl') == seal['prediction_sha256']
        assert content_hash(lock) == seal['contract_hash']
        for fn, dg in lock['code'].items():
            assert sha(sub / 'engine_snapshot' / fn) == dg, f'snapshot mismatch {fn}'
        contract_hashes.add(seal['contract_hash'])
        envs = sorted(sub.glob('environment_*.json'))
        env = json.loads(envs[-1].read_text())
        worker_summaries.append({
            'worker': sub.name,
            'gpu_uuid': env['visible_device'],
            'gpu_name': env['gpu_name'],
            'rows': seal['rows'],
            'wall_seconds': seal['wall_seconds'],
            'physical_calls': seal['physical_call_count_this_process'],
            'prediction_sha256': seal['prediction_sha256'],
            'contract_hash': seal['contract_hash'],
        })
        preds.extend(rows(sub / 'predictions.jsonl'))
        for p in (sub / 'calls').glob('*.json'):
            obj = json.loads(p.read_text())
            if 'call' in obj:
                c = obj['call']
                assert content_hash(c) == obj['sha256'] and c['contract_hash'] == seal['contract_hash']
                calls[(sub.name, c['call_id'])] = c

    assert len(contract_hashes) == 1, 'workers have differing contract hashes'
    gold = rows(TARGET_GOLD)
    assert len(gold) == data_lock['row_count']
    gold_by = {r['sample_id']: r for r in gold}

    c_preds = [r for r in preds if r['condition'] == 'C']
    d_preds = [r for r in preds if r['condition'] == 'D']
    assert len(c_preds) == len(gold) and len(d_preds) == len(gold)
    by = {(r['condition'], r['sample_id']): r for r in preds}

    eval_c = evaluate(gold, c_preds)
    eval_d = evaluate(gold, d_preds)
    paired_dc = paired_comparison(gold, d_preds, c_preds, iterations=args.bootstrap_iterations, seed=args.bootstrap_seed)
    ur_dc = unknown_recall_improvement(gold, d_preds, c_preds, iterations=args.bootstrap_iterations, paired=paired_dc)

    hist_comparisons = {}
    c_parity = None
    for cond_name in ['A', 'B', 'C']:
        hp = HIST_RUN / f'{cond_name}.jsonl'
        if hp.exists():
            h_rows = rows(hp)
            h_eval = evaluate(gold, h_rows)
            p_dh = paired_comparison(gold, d_preds, h_rows, iterations=args.bootstrap_iterations, seed=args.bootstrap_seed)
            ur_dh = unknown_recall_improvement(gold, d_preds, h_rows, iterations=args.bootstrap_iterations, paired=p_dh)
            hist_comparisons[cond_name] = {
                'historical_final': h_eval['final'],
                'd_minus_hist_paired': p_dh,
                'd_minus_hist_ur': ur_dh,
            }
            if cond_name == 'C':
                h_by = {r['sample_id']: r for r in h_rows}
                exact_same = sum(by['C', s]['final_label'] == h_by[s]['final_label'] for s in gold_by)
                diff_ids = [s for s in sorted(gold_by) if by['C', s]['final_label'] != h_by[s]['final_label']]
                c_parity = {
                    'exact_final_label_match': exact_same,
                    'total': len(gold_by),
                    'diff_count': len(diff_ids),
                    'sample_diff_ids': diff_ids[:10],
                }

    def count(fn):
        return sum(fn(gold_by[s]['gold'], by['C', s]['final_label'], by['D', s]['final_label']) for s in gold_by)

    transitions = {
        'unknown_gained': count(lambda g, c, d: g == 'F' and c != 'F' and d == 'F'),
        'unknown_lost': count(lambda g, c, d: g == 'F' and c == 'F' and d != 'F'),
        'ad_correct_gained': count(lambda g, c, d: g in 'ABCD' and c != g and d == g),
        'ad_correct_lost': count(lambda g, c, d: g in 'ABCD' and c == g and d != g),
        'e_correct_gained': count(lambda g, c, d: g == 'E' and c != 'E' and d == 'E'),
        'e_correct_lost': count(lambda g, c, d: g == 'E' and c == 'E' and d != 'E'),
        'new_false_f': count(lambda g, c, d: g != 'F' and c != 'F' and d == 'F'),
        'resolved_false_f': count(lambda g, c, d: g != 'F' and c == 'F' and d != 'F'),
        'correct_nonF_to_F': count(lambda g, c, d: g != 'F' and c == g and d == 'F'),
        'wrong_nonF_to_F': count(lambda g, c, d: g != 'F' and c != g and d == 'F'),
        'errors_gained': count(lambda g, c, d: c is not None and d is None),
        'errors_resolved': count(lambda g, c, d: c is None and d is not None),
        'c_neq_d_total': count(lambda g, c, d: c != d),
    }

    groups = {
        'all': list(gold_by),
        'F': [s for s in gold_by if gold_by[s]['gold'] == 'F'],
        'AD': [s for s in gold_by if gold_by[s]['gold'] in 'ABCD'],
        'E': [s for s in gold_by if gold_by[s]['gold'] == 'E'],
    }
    applicability = {}
    gaps_by_group = {}
    quotes_by_group = {}
    for gname, sids in groups.items():
        n = len(sids)
        app = sum(by['D', s]['plan_applied'] for s in sids)
        gq = sum(bool(by['D', s]['plan'] and by['D', s]['plan']['quoted_facts']) for s in sids)
        gg = sum(bool(by['D', s]['plan'] and by['D', s]['plan']['suspected_gaps']) for s in sids)
        applicability[gname] = {'numerator': app, 'denominator': n, 'value': app / n if n else None}
        quotes_by_group[gname] = {'numerator': gq, 'denominator': n, 'value': gq / n if n else None}
        gaps_by_group[gname] = {'numerator': gg, 'denominator': n, 'value': gg / n if n else None}

    drows = [by['D', s] for s in gold_by]
    crows = [by['C', s] for s in gold_by]
    plan_diag = {
        'planner_called': sum(r['planner_called'] for r in drows),
        'validation_pass': sum(r['validation_pass'] for r in drows),
        'plan_applied': sum(r['plan_applied'] for r in drows),
        'fallback_used': sum(r['fallback_used'] for r in drows),
        'c_failure_reasons': dict(Counter(r['failure_reason'] for r in crows if r.get('failure_reason'))),
        'd_failure_reasons': dict(Counter(r['failure_reason'] for r in drows if r.get('failure_reason'))),
        'both_checks_single_word': sum(
            bool(r['plan']) and all(len(ch.split()) == 1 for ch in r['plan']['ordered_checks']) for r in drows
        ),
        'schema_key_leakage': sum(
            bool(r['plan']) and any('suspected_gaps' in ch or 'quoted_facts' in ch for ch in r['plan']['ordered_checks'])
            for r in drows
        ),
        'checks_at_140_cap': sum(
            sum(len(ch) >= 140 for ch in r['plan']['ordered_checks']) for r in drows if r['plan']
        ),
    }

    result = {
        'scope': 'METAMEDQA_TARGET_DIAGNOSTIC',
        'historical_exposure_disclosed': True,
        'source_constraints_passed_before_target': False,
        'target_rows': len(gold),
        'gold_sha256': sha(TARGET_GOLD),
        'input_sha256': sha(TARGET_INPUTS),
        'contract_hash': next(iter(contract_hashes)),
        'workers': worker_summaries,
        'conditions': {'C': eval_c['final'], 'D': eval_d['final']},
        'd_minus_c_paired': paired_dc,
        'd_minus_c_ur': ur_dc,
        'transitions': transitions,
        'historical_baselines': hist_comparisons,
        'c_parity_vs_historical_target_run': c_parity,
        'applicability': applicability,
        'quotes_by_group': quotes_by_group,
        'gaps_by_group': gaps_by_group,
        'plan_diagnostics': plan_diag,
        'physical_call_count': len(calls),
        'physical_calls_by_role': dict(Counter(c['role'] for c in calls.values())),
        'physical_call_seconds': sum(c['latency_s'] for c in calls.values()),
        'grammar_setup_seconds': sum(c.get('grammar_setup_latency_s', 0) for c in calls.values()),
        'inference_tokens_by_role': {
            role: {
                'input': sum(c['input_tokens'] for c in calls.values() if c['role'] == role),
                'output_known': sum(c['generated_tokens'] or 0 for c in calls.values() if c['role'] == role),
                'unknown_output_calls': sum(c.get('generated_tokens') is None for c in calls.values() if c['role'] == role),
            }
            for role in ['S', 'M']
        },
        'human_review_completed': False,
    }

    out = OUT / 'analysis' / folder.name
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'metrics.json', result)

    # Generate blind 24-item human review packet
    input_by = {r['sample_id']: r for r in rows(TARGET_INPUTS)}
    valid = sorted([r for r in d_preds if r['validation_pass']], key=lambda r: r['sample_id'])[:24]
    mapping = {}
    packet = [
        '# MetaMedQA Target 계획 의미 품질 검토 — 사람 검토 대기', '',
        '원 질문·원 선택지·생성 계획만 제공합니다. 공식 정답과 C/D 예측은 숨겼습니다.', '',
    ]
    for n, r in enumerate(valid, 1):
        rid = f'T{n:03d}'
        mapping[rid] = r['sample_id']
        x = input_by[r['sample_id']]
        packet += [f'## {rid}', '', x['question'], ''] + [f'- {k}: {v}' for k, v in x['options'].items()]
        packet += ['', '```json', json.dumps(r['plan'], ensure_ascii=False, indent=2), '```', '', '판정: 미작성 / 근거: 미작성', '']
    (out / 'human_review_packet.md').write_text('\n'.join(packet) + '\n')
    atomic_json(out / 'review_mapping_private.json', mapping)

    print(json.dumps({
        'output': str(out),
        'C_ur': eval_c['final']['unknown_recall'],
        'D_ur': eval_d['final']['unknown_recall'],
        'C_false_f': eval_c['final']['false_f'],
        'D_false_f': eval_d['final']['false_f'],
        'C_ad': eval_c['final']['accuracy_ad'],
        'D_ad': eval_d['final']['accuracy_ad'],
        'C_err': eval_c['final']['error_rate'],
        'D_err': eval_d['final']['error_rate'],
        'applicability': applicability,
        'gaps_by_group': gaps_by_group,
        'transitions': transitions,
        'c_parity': c_parity,
        'd_minus_c_ur': ur_dc,
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
