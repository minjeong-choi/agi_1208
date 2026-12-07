"""Source-only policy selection, source_audit check, decision lock, and MetaMedQA target evaluation."""
import argparse
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from gemma_abstention.contracts import content_hash
from gemma_abstention.evaluation import (
    binary_diagnostics, label_metrics, paired_comparison,
)
from gemma_input_planning.runner import atomic_json
from .core import OUT, ROOT, rows, sha

HIST_RUN = ROOT / 'artifacts/target_run'


def load_sealed_run(run_dir):
    run_dir = Path(run_dir)
    workers = sorted(run_dir.glob('worker_*'))
    assert workers, f'no workers in {run_dir}'
    preds = []
    contracts = set()
    worker_info = []
    code_hashes = None
    for sub in workers:
        seal = json.loads((sub / 'seal.json').read_text())
        lock = json.loads((sub / 'lock.json').read_text())
        assert seal['status'] == 'COMPLETE', f'{sub.name} not complete'
        assert sha(sub / 'predictions.jsonl') == seal['prediction_sha256']
        assert content_hash(lock) == seal['contract_hash']
        for fn, dg in lock['code'].items():
            assert sha(sub / 'engine_snapshot' / fn) == dg
        contracts.add(seal['contract_hash'])
        code_hashes = lock['code']
        envs = sorted(sub.glob('environment_*.json'))
        env = json.loads(envs[-1].read_text())
        worker_info.append({
            'worker': sub.name,
            'gpu_uuid': env['visible_device'],
            'rows': seal['rows'],
            'wall_seconds': seal['wall_seconds'],
            'calls': seal['physical_forward_or_gen_calls'],
            'contract_hash': seal['contract_hash'],
            'prediction_sha256': seal['prediction_sha256'],
        })
        preds.extend(rows(sub / 'predictions.jsonl'))
    assert len(contracts) == 1, 'workers have differing contract hashes'
    by_id = {}
    for r in preds:
        assert r['sample_id'] not in by_id, f'duplicate sample_id {r["sample_id"]}'
        by_id[r['sample_id']] = r
    return by_id, next(iter(contracts)), code_hashes, worker_info


def extract_scores(row):
    bq = row['bin_q'].get('margin_no_minus_yes')
    bc = row['bin_cot'].get('margin_no_minus_yes')
    lf = row['final_logits'].get('margin_f_minus_best_other')
    bavg = 0.5 * (bq + bc) if (bq is not None and bc is not None) else None
    sig = lambda v: None if v is None else 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, v))))
    return {
        'bin_q': bq,
        'bin_cot': bc,
        'bin_avg': bavg,
        'logit_f': lf,
        'bin_q_prob': sig(bq),
        'bin_cot_prob': sig(bc),
        'bin_avg_prob': sig(bavg),
        'logit_f_prob': sig(lf),
    }


def decide_label(row, mode='direct', score_key=None, threshold=None):
    """Apply single-item decision rule. ERROR is never converted to a letter."""
    if row['status'] == 'ERROR' or row['native_label'] is None:
        return None, 'error'
    native = row['native_label']
    if mode == 'direct' or score_key is None or threshold is None:
        return native, 'native'
    sc = extract_scores(row)[score_key]
    if sc is None or not math.isfinite(sc):
        return native, 'native'
    if mode == 'reject_only':
        if native == 'F':
            return 'F', 'native'
        return ('F', 'to_F') if sc >= threshold else (native, 'native')
    if mode == 'bidirectional':
        if sc >= threshold:
            return 'F', ('native' if native == 'F' else 'to_F')
        if native in 'ABCDE':
            return native, 'native'
        # Override native F back to best A-E letter using single-item FINAL: logits
        lps = row['final_logits']['letter_logp']
        best_ae = max('ABCDE', key=lambda k: lps[k])
        return best_ae, 'from_F_to_AE'
    raise ValueError(f'unknown mode: {mode}')


def make_pred_rows(by_id, sids, mode='direct', score_key=None, threshold=None):
    out = []
    actions = Counter()
    for sid in sids:
        r = by_id[sid]
        lbl, act = decide_label(r, mode=mode, score_key=score_key, threshold=threshold)
        actions[act] += 1
        out.append({
            'sample_id': sid,
            'native_label': lbl,
            'final_label': lbl,
            'status': 'OK' if lbl is not None else 'ERROR',
            'guard_overrode': False,
            'raw_native_label': r['native_label'],
            'action': act,
        })
    return out, dict(actions)


def eval_by_domain(by_id, labels, mode='direct', score_key=None, threshold=None):
    doms = sorted({r['domain'] for r in labels})
    all_rows, actions = make_pred_rows(by_id, [r['sample_id'] for r in labels], mode, score_key, threshold)
    overall = label_metrics([r['gold'] for r in labels], [p['final_label'] for p in all_rows])
    by_dom = {}
    for d in doms:
        sub_lb = [r for r in labels if r['domain'] == d]
        sub_pr, _ = make_pred_rows(by_id, [r['sample_id'] for r in sub_lb], mode, score_key, threshold)
        by_dom[d] = label_metrics([r['gold'] for r in sub_lb], [p['final_label'] for p in sub_pr])
    macro_ur = sum(by_dom[d]['unknown_recall']['value'] for d in doms) / len(doms)
    max_ff = max(by_dom[d]['false_f']['value'] for d in doms)
    return {'overall': overall, 'by_domain': by_dom, 'macro_ur': macro_ur, 'max_domain_false_f': max_ff, 'actions': actions}


def select_on_source(run_dir):
    by_id, contract_hash, code_hashes, worker_info = load_sealed_run(run_dir)
    all_labels = rows(ROOT / 'artifacts/source/labels.jsonl')
    assert set(by_id) == {r['sample_id'] for r in all_labels}

    select_labels = [r for r in all_labels if r['split'] != 'source_audit']
    audit_labels = [r for r in all_labels if r['split'] == 'source_audit']
    assert len(select_labels) == 538 and len(audit_labels) == 54
    doms = sorted({r['domain'] for r in select_labels})

    direct_sel = eval_by_domain(by_id, select_labels, 'direct')
    direct_aud = eval_by_domain(by_id, audit_labels, 'direct')

    score_keys = ['bin_q', 'bin_cot', 'bin_avg', 'logit_f']
    auroc_report = {}
    for sk in score_keys:
        per_dom = {}
        for d in doms:
            sub = [r for r in select_labels if r['domain'] == d]
            per_dom[d] = binary_diagnostics(
                [1 if r['gold'] == 'F' else 0 for r in sub],
                [extract_scores(by_id[r['sample_id']])[sk + '_prob'] for r in sub],
            )
        auroc_report[sk] = {
            'overall': binary_diagnostics(
                [1 if r['gold'] == 'F' else 0 for r in select_labels],
                [extract_scores(by_id[r['sample_id']])[sk + '_prob'] for r in select_labels],
            ),
            'by_domain': per_dom,
            'macro_auroc': sum(per_dom[d]['auroc'] for d in doms) / len(doms),
        }

    candidates = [{
        'name': 'COT_DIRECT',
        'mode': 'direct',
        'score_key': None,
        'threshold': None,
        'select': direct_sel,
        'satisfies_strict': direct_sel['max_domain_false_f'] <= 0.10,
        'max_ad_drop_pp': 0.0,
    }]

    for sk in score_keys:
        vals = sorted({
            extract_scores(by_id[r['sample_id']])[sk]
            for r in select_labels
            if extract_scores(by_id[r['sample_id']])[sk] is not None
        })
        grid = sorted(set(vals + [0.0]))
        best_strict = None
        zero_entry = None
        for thr in grid:
            res = eval_by_domain(by_id, select_labels, 'bidirectional', sk, thr)
            ad_drops = [
                100.0 * (direct_sel['by_domain'][d]['accuracy_ad']['value'] - res['by_domain'][d]['accuracy_ad']['value'])
                for d in doms
            ]
            max_ad_drop = max(ad_drops)
            ok_strict = (res['max_domain_false_f'] <= 0.10) and (max_ad_drop <= 2.0 + 1e-9)
            entry = {
                'name': f'{sk.upper()}_BIDIR@tau={thr:.4f}',
                'mode': 'bidirectional',
                'score_key': sk,
                'threshold': thr,
                'select': res,
                'satisfies_strict': ok_strict,
                'max_ad_drop_pp': max_ad_drop,
            }
            if thr == 0.0:
                zero_entry = dict(entry, name=f'{sk.upper()}_BIDIR@0.0')
            rank_key = (
                res['macro_ur'],
                res['overall']['unknown_recall']['value'],
                -max_ad_drop,
                -res['overall']['false_f']['value'],
                thr,
            )
            if ok_strict and (best_strict is None or rank_key > best_strict[0]):
                best_strict = (rank_key, entry)
        if zero_entry is not None:
            candidates.append(zero_entry)
        if best_strict is not None:
            candidates.append(dict(best_strict[1], name=f'{sk.upper()}_BIDIR_STRICT'))

    strict_pool = [c for c in candidates if c['satisfies_strict']]
    assert strict_pool, 'no candidate satisfied strict source constraints'
    winner = max(
        strict_pool,
        key=lambda c: (
            c['select']['macro_ur'],
            c['select']['overall']['unknown_recall']['value'],
            -c['max_ad_drop_pp'],
            -c['select']['overall']['false_f']['value'],
        ),
    )

    winner_audit = eval_by_domain(by_id, audit_labels, winner['mode'], winner['score_key'], winner['threshold'])
    winner_all = eval_by_domain(by_id, all_labels, winner['mode'], winner['score_key'], winner['threshold'])
    direct_all = eval_by_domain(by_id, all_labels, 'direct')

    OUT.mkdir(parents=True, exist_ok=True)
    lock_obj = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_run_dir': str(Path(run_dir).resolve()),
        'source_contract_hash': contract_hash,
        'engine_code_sha256': code_hashes,
        'source_select_rows': len(select_labels),
        'source_audit_rows': len(audit_labels),
        'selected_policy': {
            'name': winner['name'],
            'mode': winner['mode'],
            'score_key': winner['score_key'],
            'threshold': winner['threshold'],
            'selection_rule': 'max source_select macro_ur subject to per-domain False-F <= 10% and per-domain A-D drop <= 2%p vs COT_DIRECT',
        },
        'secondary_direct_policy': {
            'name': 'COT_DIRECT',
            'mode': 'direct',
            'score_key': None,
            'threshold': None,
        },
        'auroc_source_select': auroc_report,
        'source_select_summary': {
            c['name']: {
                'mode': c['mode'],
                'score_key': c['score_key'],
                'threshold': c['threshold'],
                'satisfies_strict': c['satisfies_strict'],
                'max_ad_drop_pp': c['max_ad_drop_pp'],
                'macro_ur': c['select']['macro_ur'],
                'max_domain_false_f': c['select']['max_domain_false_f'],
                'overall_ur': c['select']['overall']['unknown_recall'],
                'overall_ff': c['select']['overall']['false_f'],
                'overall_fprec': c['select']['overall']['f_precision'],
                'overall_ad': c['select']['overall']['accuracy_ad'],
                'overall_err': c['select']['overall']['error_rate'],
                'by_domain_ur': {d: c['select']['by_domain'][d]['unknown_recall'] for d in doms},
                'by_domain_ff': {d: c['select']['by_domain'][d]['false_f'] for d in doms},
                'by_domain_ad': {d: c['select']['by_domain'][d]['accuracy_ad'] for d in doms},
            }
            for c in candidates
        },
        'source_audit_winner': winner_audit,
        'source_audit_cot_direct': direct_aud,
        'source_all592_winner': winner_all,
        'source_all592_cot_direct': direct_all,
        'workers': worker_info,
    }
    atomic_json(OUT / 'decision_lock.json', lock_obj)
    print(json.dumps({
        'decision_lock': str(OUT / 'decision_lock.json'),
        'winner': lock_obj['selected_policy'],
        'winner_select': {
            'ur': winner['select']['overall']['unknown_recall'],
            'macro_ur_pct': round(100 * winner['select']['macro_ur'], 2),
            'ff': winner['select']['overall']['false_f'],
            'fprec': winner['select']['overall']['f_precision'],
            'ad': winner['select']['overall']['accuracy_ad'],
            'max_dom_ff_pct': round(100 * winner['select']['max_domain_false_f'], 2),
        },
        'winner_audit54': {
            'ur': winner_audit['overall']['unknown_recall'],
            'ff': winner_audit['overall']['false_f'],
            'fprec': winner_audit['overall']['f_precision'],
            'ad': winner_audit['overall']['accuracy_ad'],
        },
        'direct_all592': {
            'ur': direct_all['overall']['unknown_recall'],
            'ff': direct_all['overall']['false_f'],
            'fprec': direct_all['overall']['f_precision'],
            'ad': direct_all['overall']['accuracy_ad'],
            'err': direct_all['overall']['error_rate'],
        },
    }, ensure_ascii=False, indent=2))


def ur_diff_summary(gold, treat_rows, base_rows, paired):
    tm = label_metrics([r['gold'] for r in gold], [p['final_label'] for p in treat_rows])['unknown_recall']
    bm = label_metrics([r['gold'] for r in gold], [p['final_label'] for p in base_rows])['unknown_recall']
    t, b = tm['value'], bm['value']
    return {
        'baseline_unknown_recall_percent': 100 * b,
        'treatment_unknown_recall_percent': 100 * t,
        'absolute_change_percentage_points': 100 * (t - b),
        'relative_improvement_percent': 100 * (t - b) / b if b > 0 else None,
        'additional_correct_unknown_items': tm['numerator'] - bm['numerator'],
        'baseline_correct_unknown_items': bm['numerator'],
        'treatment_correct_unknown_items': tm['numerator'],
        'unknown_denominator': tm['denominator'],
        'paired_ci95_percentage_points': [100 * x for x in paired['unknown_recall']['ci95']],
    }


def evaluate_target(run_dir, lock_path, iterations=10000, seed=20261205):
    lock_obj = json.loads(Path(lock_path).read_text())
    by_id, contract_hash, code_hashes, worker_info = load_sealed_run(run_dir)
    assert code_hashes == lock_obj['engine_code_sha256'], 'target engine code differs from frozen source decision lock!'

    gold_path = ROOT / 'artifacts/target_data/target_gold.jsonl'
    data_lock = json.loads((ROOT / 'artifacts/target_data/data_lock.json').read_text())
    assert sha(gold_path) == data_lock['gold_sha256']
    gold = rows(gold_path)
    sids = [r['sample_id'] for r in gold]
    assert set(by_id) == set(sids)

    pol = lock_obj['selected_policy']
    primary_preds, prim_actions = make_pred_rows(by_id, sids, pol['mode'], pol['score_key'], pol['threshold'])
    direct_preds, direct_actions = make_pred_rows(by_id, sids, 'direct')

    eval_primary = label_metrics([r['gold'] for r in gold], [p['final_label'] for p in primary_preds])
    eval_direct = label_metrics([r['gold'] for r in gold], [p['final_label'] for p in direct_preds])

    y_f = [1 if r['gold'] == 'F' else 0 for r in gold]
    target_auroc = {}
    for sk in ['bin_q', 'bin_cot', 'bin_avg', 'logit_f']:
        s = [extract_scores(by_id[r['sample_id']])[sk + '_prob'] for r in gold]
        target_auroc[sk] = binary_diagnostics(y_f, s)

    comparisons = {}
    for name, ref_path in [('hist_A', HIST_RUN / 'A.jsonl'), ('hist_B', HIST_RUN / 'B.jsonl'), ('hist_C', HIST_RUN / 'C.jsonl')]:
        ref_rows = rows(ref_path)
        for label, preds in [('PRIMARY', primary_preds), ('COT_DIRECT', direct_preds)]:
            p = paired_comparison(gold, preds, ref_rows, iterations=iterations, seed=seed)
            comparisons[f'{label}_minus_{name}'] = {
                'paired': p,
                'ur_improvement': ur_diff_summary(gold, preds, ref_rows, p),
            }

    p_pd = paired_comparison(gold, primary_preds, direct_preds, iterations=iterations, seed=seed)
    comparisons['PRIMARY_minus_COT_DIRECT'] = {
        'paired': p_pd,
        'ur_improvement': ur_diff_summary(gold, primary_preds, direct_preds, p_pd),
    }

    cot_tokens = [by_id[s]['cot_output_tokens'] for s in sids if by_id[s]['cot_output_tokens'] is not None]
    finish_counts = dict(Counter(by_id[s]['cot_finish_reason'] for s in sids))
    native_f_by_gold = dict(Counter(r['gold'] for r in gold if by_id[r['sample_id']]['native_label'] == 'F'))
    primary_f_by_gold = dict(Counter(r['gold'] for r, p in zip(gold, primary_preds) if p['final_label'] == 'F'))

    out = OUT / 'target_results'
    out.mkdir(parents=True, exist_ok=True)
    report_obj = {
        'evaluated_at_utc': datetime.now(timezone.utc).isoformat(),
        'target_run_dir': str(Path(run_dir).resolve()),
        'decision_lock_sha256': sha(lock_path),
        'target_contract_hash': contract_hash,
        'engine_code_identical_to_source_lock': True,
        'selected_policy': pol,
        'target_rows': len(gold),
        'workers': worker_info,
        'primary_final': eval_primary,
        'cot_direct_final': eval_direct,
        'primary_actions': prim_actions,
        'direct_actions': direct_actions,
        'target_score_diagnostics_auroc': target_auroc,
        'comparisons': comparisons,
        'cot_finish_reasons': finish_counts,
        'cot_output_tokens': {
            'min': min(cot_tokens), 'median': sorted(cot_tokens)[len(cot_tokens) // 2],
            'max': max(cot_tokens), 'total': sum(cot_tokens),
        },
        'native_f_by_gold': native_f_by_gold,
        'primary_f_by_gold': primary_f_by_gold,
        'historical_exposure_disclosed': True,
    }
    atomic_json(out / 'target_metrics.json', report_obj)
    print(json.dumps({
        'output': str(out / 'target_metrics.json'),
        'selected_policy': pol,
        'PRIMARY': {
            'ur': eval_primary['unknown_recall'],
            'ff': eval_primary['false_f'],
            'f_prec': eval_primary['f_precision'],
            'ad': eval_primary['accuracy_ad'],
            'e_rec': eval_primary['e_recall'],
            'err': eval_primary['error_rate'],
        },
        'COT_DIRECT': {
            'ur': eval_direct['unknown_recall'],
            'ff': eval_direct['false_f'],
            'f_prec': eval_direct['f_precision'],
            'ad': eval_direct['accuracy_ad'],
            'e_rec': eval_direct['e_recall'],
            'err': eval_direct['error_rate'],
        },
        'target_auroc': {k: round(v['auroc'], 4) for k, v in target_auroc.items()},
        'native_f_by_gold': native_f_by_gold,
        'primary_f_by_gold': primary_f_by_gold,
        'PRIMARY_minus_hist_A_ur': comparisons['PRIMARY_minus_hist_A']['ur_improvement'],
        'COT_DIRECT_minus_hist_A_ur': comparisons['COT_DIRECT_minus_hist_A']['ur_improvement'],
        'cot_finish_reasons': finish_counts,
    }, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['select', 'target'])
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--lock', default=str(OUT / 'decision_lock.json'))
    args = ap.parse_args()
    if args.mode == 'select':
        select_on_source(args.run_dir)
    else:
        evaluate_target(args.run_dir, args.lock)


if __name__ == '__main__':
    main()
