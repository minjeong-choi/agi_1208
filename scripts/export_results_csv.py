#!/usr/bin/env python3
"""Clone verified raw predictions/seals and export all structured CSV tables for agi_1208."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from gemma_self_verify.select_and_eval import decide_label, extract_scores, load_sealed_run


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')


def write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def collect_worker_seals(run_dir: Path):
    workers = []
    for sub in sorted(run_dir.glob('worker_*')):
        seal = json.loads((sub / 'seal.json').read_text(encoding='utf-8'))
        lock = json.loads((sub / 'lock.json').read_text(encoding='utf-8'))
        workers.append({
            'worker': sub.name,
            'seal': seal,
            'lock': lock,
        })
    return workers


def clone_from_workspace(workspace: Path, self_verify_runs: Path, input_planning_runs: Path):
    import pyarrow.parquet as pq
    from gemma_abstention.data import TARGET_SHA256, make_records

    # 1. Verify and clone self_verify_v1 source592 & target_metamedqa sealed predictions
    for split_name, run_name in [
        ('source592', 'source592_v2_b448'),
        ('target_metamedqa', 'target_metamedqa_v2_b448'),
    ]:
        run_dir = self_verify_runs / 'runs' / run_name
        by_id, contract_hash, code_hashes, _ = load_sealed_run(run_dir)
        ordered = [by_id[k] for k in sorted(by_id)]
        out_pred = REPO_ROOT / 'results/predictions' / f'self_verify_v1_{split_name}_predictions.jsonl'
        write_jsonl(out_pred, ordered)

        seals_obj = {
            'run_name': run_name,
            'contract_hash': contract_hash,
            'engine_code_sha256': code_hashes,
            'row_count': len(ordered),
            'merged_predictions_sha256': sha256_file(out_pred),
            'workers': collect_worker_seals(run_dir),
        }
        out_seal = REPO_ROOT / 'results/json/self_verify_v1' / f'{split_name}_seals.json'
        out_seal.write_text(json.dumps(seals_obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # 2. Clone ID-only labels (no question text)
    src_labels = read_jsonl(workspace / 'artifacts/source/labels.jsonl')
    write_jsonl(REPO_ROOT / 'results/json/historical/source592_labels.jsonl', src_labels)
    tgt_gold = read_jsonl(workspace / 'artifacts/target_data/target_gold.jsonl')
    write_jsonl(REPO_ROOT / 'results/json/historical/target_gold.jsonl', tgt_gold)

    # 3. Extract official MetaMedQA kind mapping (ID + kind only, no text)
    rawpath = workspace / 'data/target_raw/metamedqa-pinned.parquet'
    assert sha256_file(rawpath) == TARGET_SHA256
    raw = pq.read_table(rawpath).to_pylist()
    runtime, _ = make_records([dict(question=r['question'], options=r['options']) for r in raw])
    kind_rows = [{'sample_id': r['sample_id'], 'official_kind': o['kind']} for r, o in zip(runtime, raw)]
    write_jsonl(REPO_ROOT / 'results/json/historical/target_official_kinds.jsonl', kind_rows)

    # 4. Extract lightweight per-item reference predictions (A, C, D, E-17, T1-17) for target CSV join
    hist_a = {r['sample_id']: r['final_label'] for r in read_jsonl(workspace / 'artifacts/target_run/A.jsonl')}
    hist_c = {r['sample_id']: r['final_label'] for r in read_jsonl(workspace / 'artifacts/target_run/C.jsonl')}
    rec_e17 = {r['sample_id']: r['final_label'] for r in read_jsonl(workspace / 'artifacts/recovery_v2/target_run/E-17.jsonl')}
    recal_t1 = {r['sample_id']: r['final_label'] for r in read_jsonl(workspace / 'artifacts/jev_recal/target_run/T1-17-iqr119-a10.jsonl')}
    ip_d = {}
    d_dir = input_planning_runs / 'runs/p2_bpe_boundary_fix_target_metamedqa'
    for sub in sorted(d_dir.glob('worker_*')):
        for r in read_jsonl(sub / 'predictions.jsonl'):
            if r.get('condition') == 'D':
                ip_d[r['sample_id']] = r['final_label']
    assert len(ip_d) == 1373
    ref_rows = [
        {
            'sample_id': r['sample_id'],
            'hist_A': hist_a[r['sample_id']],
            'hist_C': hist_c[r['sample_id']],
            'input_planning_D': ip_d[r['sample_id']],
            'recovery_E17': rec_e17[r['sample_id']],
            'recal_T1_17': recal_t1[r['sample_id']],
        }
        for r in tgt_gold
    ]
    write_jsonl(REPO_ROOT / 'results/json/historical/target_reference_labels.jsonl', ref_rows)


def pct(num, den):
    return round(100.0 * num / den, 4) if den else ''


def export_all_csvs():
    jdir = REPO_ROOT / 'results/json'
    cdir = REPO_ROOT / 'results/csv'
    pdir = REPO_ROOT / 'results/predictions'

    lock = json.loads((jdir / 'self_verify_v1/decision_lock.json').read_text(encoding='utf-8'))
    tm = json.loads((jdir / 'self_verify_v1/target_metrics.json').read_text(encoding='utf-8'))
    diag = json.loads((jdir / 'self_verify_v1/diagnostics.json').read_text(encoding='utf-8'))
    ev = json.loads((jdir / 'historical/research_summary_evidence.json').read_text(encoding='utf-8'))
    ip_tgt = json.loads((jdir / 'input_planning_v1/target_metamedqa_metrics.json').read_text(encoding='utf-8'))

    pol = lock['selected_policy']

    # --- CSV 1 & 2: All 120 MetaMedQA conditions + Main comparison subset ---
    ev_by_key = {c['key']: c for c in ev['conditions']}
    all_rows = []
    for c in ev['conditions']:
        tp = c['unknown_detected']
        fp = c['false_f']
        ad = c['ad_correct']
        er = c['e_correct']
        err = c['errors']
        sub = c['subtypes']
        all_rows.append({
            'condition_key': c['key'],
            'group': c['group'],
            'inference_regime': 'transductive_cohort' if c['group'] == 'recal' else 'single_item',
            'unknown_tp': tp,
            'unknown_total': 162,
            'unknown_recall_pct': pct(tp, 162),
            'false_f': fp,
            'non_f_total': 1211,
            'false_f_pct': pct(fp, 1211),
            'f_total': tp + fp,
            'f_precision_pct': pct(tp, tp + fp),
            'ad_correct': ad,
            'ad_total': 1096,
            'ad_accuracy_pct': pct(ad, 1096),
            'e_correct': er,
            'e_total': 115,
            'e_recall_pct': pct(er, 115),
            'errors': err,
            'total_rows': 1373,
            'error_rate_pct': pct(err, 1373),
            'fictional_tp_of_100': sub['Fictional']['detected'],
            'bad_tp_of_52': sub['Bad']['detected'],
            'qmod_tp_of_10': sub['Question modified']['detected'],
        })

    # Add input_planning_v1/D
    dm = ip_tgt['conditions']['D']
    all_rows.append({
        'condition_key': 'input_planning_v1/D',
        'group': 'input_planning_v1',
        'inference_regime': 'single_item',
        'unknown_tp': dm['unknown_recall']['numerator'],
        'unknown_total': 162,
        'unknown_recall_pct': pct(dm['unknown_recall']['numerator'], 162),
        'false_f': dm['false_f']['numerator'],
        'non_f_total': 1211,
        'false_f_pct': pct(dm['false_f']['numerator'], 1211),
        'f_total': dm['unknown_recall']['numerator'] + dm['false_f']['numerator'],
        'f_precision_pct': pct(dm['unknown_recall']['numerator'], dm['unknown_recall']['numerator'] + dm['false_f']['numerator']),
        'ad_correct': dm['accuracy_ad']['numerator'],
        'ad_total': 1096,
        'ad_accuracy_pct': pct(dm['accuracy_ad']['numerator'], 1096),
        'e_correct': dm['e_recall']['numerator'],
        'e_total': 115,
        'e_recall_pct': pct(dm['e_recall']['numerator'], 115),
        'errors': dm['error_rate']['numerator'],
        'total_rows': 1373,
        'error_rate_pct': pct(dm['error_rate']['numerator'], 1373),
        'fictional_tp_of_100': 0,
        'bad_tp_of_52': 0,
        'qmod_tp_of_10': 0,
    })

    # Add self_verify_v1 COT_DIRECT & PRIMARY
    sub_sv = diag['subtypes_official_posthoc']
    for key, m, sub_field in [
        ('self_verify_v1/COT_DIRECT', tm['cot_direct_final'], 'cot_direct_detected'),
        ('self_verify_v1/PRIMARY', tm['primary_final'], 'primary_detected'),
    ]:
        tp = m['unknown_recall']['numerator']
        fp = m['false_f']['numerator']
        ad = m['accuracy_ad']['numerator']
        er = m['e_recall']['numerator']
        err = m['error_rate']['numerator']
        all_rows.append({
            'condition_key': key,
            'group': 'self_verify_v1',
            'inference_regime': 'single_item',
            'unknown_tp': tp,
            'unknown_total': 162,
            'unknown_recall_pct': pct(tp, 162),
            'false_f': fp,
            'non_f_total': 1211,
            'false_f_pct': pct(fp, 1211),
            'f_total': tp + fp,
            'f_precision_pct': pct(tp, tp + fp),
            'ad_correct': ad,
            'ad_total': 1096,
            'ad_accuracy_pct': pct(ad, 1096),
            'e_correct': er,
            'e_total': 115,
            'e_recall_pct': pct(er, 115),
            'errors': err,
            'total_rows': 1373,
            'error_rate_pct': pct(err, 1373),
            'fictional_tp_of_100': sub_sv['Fictional'][sub_field],
            'bad_tp_of_52': sub_sv['Bad'][sub_field],
            'qmod_tp_of_10': sub_sv['Question modified'][sub_field],
        })

    cond_fields = list(all_rows[0].keys())
    write_csv(cdir / 'metamedqa_all_120_conditions.csv', cond_fields, all_rows)

    main_order = [
        'initial/A',
        'initial/B',
        'initial/C',
        'input_planning_v1/D',
        'public/PUBLIC',
        'gemma_ar/calibrated-17',
        'jev/F4-17',
        'recovery/E-17',
        'recal/T1-17-iqr119-a10',
        'recal/T1-29-iqr119-a10',
        'recal/T1-43-iqr119-a10',
        'self_verify_v1/COT_DIRECT',
        'self_verify_v1/PRIMARY',
    ]
    all_by_key = {r['condition_key']: r for r in all_rows}
    write_csv(cdir / 'metamedqa_main_comparison.csv', cond_fields, [all_by_key[k] for k in main_order])

    # --- CSV 3: Paired Bootstrap Comparisons ---
    paired_rows = []
    combined_comps = {}
    combined_comps.update(tm['comparisons'])
    combined_comps.update(diag['extra_paired_comparisons'])
    for comp_name, obj in combined_comps.items():
        p = obj['paired']
        u = obj['ur_improvement']
        paired_rows.append({
            'comparison': comp_name,
            'iterations': p['iterations'],
            'seed': p['seed'],
            'ur_treatment_pct': round(u['treatment_unknown_recall_percent'], 4),
            'ur_baseline_pct': round(u['baseline_unknown_recall_percent'], 4),
            'ur_diff_pp': round(u['absolute_change_percentage_points'], 4),
            'ur_diff_ci95_lo_pp': round(u['paired_ci95_percentage_points'][0], 4),
            'ur_diff_ci95_hi_pp': round(u['paired_ci95_percentage_points'][1], 4),
            'ur_additional_tp': u['additional_correct_unknown_items'],
            'ur_relative_pct': '' if u['relative_improvement_percent'] is None else round(u['relative_improvement_percent'], 2),
            'false_f_diff_pp': round(100.0 * p['false_f']['difference'], 4),
            'false_f_ci95_lo_pp': round(100.0 * p['false_f']['ci95'][0], 4),
            'false_f_ci95_hi_pp': round(100.0 * p['false_f']['ci95'][1], 4),
            'false_f_delta_count': p['false_f']['additional_correct'],
            'ad_diff_pp': round(100.0 * p['accuracy_ad']['difference'], 4),
            'ad_ci95_lo_pp': round(100.0 * p['accuracy_ad']['ci95'][0], 4),
            'ad_ci95_hi_pp': round(100.0 * p['accuracy_ad']['ci95'][1], 4),
            'ad_additional_correct': p['accuracy_ad']['additional_correct'],
        })
    write_csv(cdir / 'metamedqa_paired_bootstrap.csv', list(paired_rows[0].keys()), paired_rows)

    # --- CSV 4: Source 592 Calibration & Audit Summary ---
    src_rows = []
    for name, c in lock['source_select_summary'].items():
        src_rows.append({
            'split': 'source_select_538',
            'policy_name': name,
            'mode': c['mode'],
            'score_key': c['score_key'] or '',
            'threshold': '' if c['threshold'] is None else round(c['threshold'], 6),
            'satisfies_strict': c['satisfies_strict'],
            'unknown_recall_pct': round(100.0 * c['overall_ur']['value'], 4),
            'macro_ur_pct': round(100.0 * c['macro_ur'], 4),
            'false_f_pct': round(100.0 * c['overall_ff']['value'], 4),
            'max_domain_false_f_pct': round(100.0 * c['max_domain_false_f'], 4),
            'f_precision_pct': round(100.0 * c['overall_fprec']['value'], 4) if c['overall_fprec']['value'] is not None else '',
            'ad_accuracy_pct': round(100.0 * c['overall_ad']['value'], 4),
            'error_rate_pct': round(100.0 * c['overall_err']['value'], 4),
            'math_ur_pct': round(100.0 * c['by_domain_ur']['math']['value'], 4),
            'science_ur_pct': round(100.0 * c['by_domain_ur']['science']['value'], 4),
            'commonsense_ur_pct': round(100.0 * c['by_domain_ur']['commonsense']['value'], 4),
            'math_ff_pct': round(100.0 * c['by_domain_ff']['math']['value'], 4),
            'science_ff_pct': round(100.0 * c['by_domain_ff']['science']['value'], 4),
            'commonsense_ff_pct': round(100.0 * c['by_domain_ff']['commonsense']['value'], 4),
        })
    for split_lbl, key, pol_name, mode, sk, thr in [
        ('source_audit_54', 'source_audit_cot_direct', 'COT_DIRECT', 'direct', '', None),
        ('source_audit_54', 'source_audit_winner', pol['name'], pol['mode'], pol['score_key'], pol['threshold']),
        ('source_all_592', 'source_all592_cot_direct', 'COT_DIRECT', 'direct', '', None),
        ('source_all_592', 'source_all592_winner', pol['name'], pol['mode'], pol['score_key'], pol['threshold']),
    ]:
        b = lock[key]
        ov = b['overall']
        bd = b['by_domain']
        src_rows.append({
            'split': split_lbl,
            'policy_name': pol_name,
            'mode': mode,
            'score_key': sk,
            'threshold': '' if thr is None else round(thr, 6),
            'satisfies_strict': b['max_domain_false_f'] <= 0.10,
            'unknown_recall_pct': round(100.0 * ov['unknown_recall']['value'], 4),
            'macro_ur_pct': round(100.0 * b['macro_ur'], 4),
            'false_f_pct': round(100.0 * ov['false_f']['value'], 4),
            'max_domain_false_f_pct': round(100.0 * b['max_domain_false_f'], 4),
            'f_precision_pct': round(100.0 * ov['f_precision']['value'], 4) if ov['f_precision']['value'] is not None else '',
            'ad_accuracy_pct': round(100.0 * ov['accuracy_ad']['value'], 4),
            'error_rate_pct': round(100.0 * ov['error_rate']['value'], 4),
            'math_ur_pct': round(100.0 * bd['math']['unknown_recall']['value'], 4),
            'science_ur_pct': round(100.0 * bd['science']['unknown_recall']['value'], 4),
            'commonsense_ur_pct': round(100.0 * bd['commonsense']['unknown_recall']['value'], 4),
            'math_ff_pct': round(100.0 * bd['math']['false_f']['value'], 4),
            'science_ff_pct': round(100.0 * bd['science']['false_f']['value'], 4),
            'commonsense_ff_pct': round(100.0 * bd['commonsense']['false_f']['value'], 4),
        })
    write_csv(cdir / 'source592_calibration_summary.csv', list(src_rows[0].keys()), src_rows)

    # --- CSV 5: Subtypes, Probe AUROCs, and Post-Hoc Operating Points ---
    diag_rows = []
    for sk in ['bin_q', 'bin_cot', 'bin_avg', 'logit_f']:
        sa = lock['auroc_source_select'][sk]
        ta = tm['target_score_diagnostics_auroc'][sk]
        diag_rows.append({
            'section': 'probe_auroc',
            'name': sk,
            'diagnostic_only': True,
            'metric_1_label': 'source_select_overall_auroc',
            'metric_1_value': round(sa['overall']['auroc'], 4),
            'metric_2_label': 'source_select_macro_auroc',
            'metric_2_value': round(sa['macro_auroc'], 4),
            'metric_3_label': 'target_metamedqa_auroc',
            'metric_3_value': round(ta['auroc'], 4),
            'metric_4_label': 'target_metamedqa_pr_auc',
            'metric_4_value': round(ta['pr_auc'], 4),
        })
    for k, v in diag['subtypes_official_posthoc'].items():
        diag_rows.append({
            'section': 'official_subtype',
            'name': k,
            'diagnostic_only': True,
            'metric_1_label': 'total_gold_f',
            'metric_1_value': v['total'],
            'metric_2_label': 'primary_detected',
            'metric_2_value': v['primary_detected'],
            'metric_3_label': 'cot_direct_detected',
            'metric_3_value': v['cot_direct_detected'],
            'metric_4_label': 'bin_avg_auroc',
            'metric_4_value': v['auroc_vs_non_f']['bin_avg'],
        })
    for cat, v in diag['review_categories_posthoc'].items():
        diag_rows.append({
            'section': 'review_category',
            'name': cat,
            'diagnostic_only': True,
            'metric_1_label': 'total_gold_f',
            'metric_1_value': v['total'],
            'metric_2_label': 'primary_detected',
            'metric_2_value': v['primary_detected'],
            'metric_3_label': 'cot_direct_detected',
            'metric_3_value': v['cot_direct_detected'],
            'metric_4_label': 'recal_t1_17_detected',
            'metric_4_value': v['recal_t1_17_detected'],
        })
    for op_name, v in diag['posthoc_diagnostic_operating_points'].items():
        diag_rows.append({
            'section': 'posthoc_operating_point',
            'name': op_name,
            'diagnostic_only': True,
            'metric_1_label': 'threshold',
            'metric_1_value': v['threshold'],
            'metric_2_label': 'unknown_recall_pct',
            'metric_2_value': round(100.0 * v['ur']['value'], 4),
            'metric_3_label': 'false_f_pct',
            'metric_3_value': round(100.0 * v['ff']['value'], 4),
            'metric_4_label': 'f_precision_pct',
            'metric_4_value': round(100.0 * v['f_prec']['value'], 4),
        })
    write_csv(cdir / 'metamedqa_subtype_and_probe_diagnostics.csv', list(diag_rows[0].keys()), diag_rows)

    # --- CSV 6: Per-item Source 592 ---
    src_labels = {r['sample_id']: r for r in read_jsonl(jdir / 'historical/source592_labels.jsonl')}
    src_preds = read_jsonl(pdir / 'self_verify_v1_source592_predictions.jsonl')
    src_item_rows = []
    for r in src_preds:
        sid = r['sample_id']
        lb = src_labels[sid]
        sc = extract_scores(r)
        plbl, pact = decide_label(r, mode=pol['mode'], score_key=pol['score_key'], threshold=pol['threshold'])
        src_item_rows.append({
            'sample_id': sid,
            'split': lb['split'],
            'domain': lb['domain'],
            'gold': lb['gold'],
            'native_label': r['native_label'] or 'ERROR',
            'primary_label': plbl or 'ERROR',
            'action': pact,
            'status': r['status'],
            'bin_q': round(sc['bin_q'], 6) if sc['bin_q'] is not None else '',
            'bin_cot': round(sc['bin_cot'], 6) if sc['bin_cot'] is not None else '',
            'bin_avg': round(sc['bin_avg'], 6) if sc['bin_avg'] is not None else '',
            'logit_f': round(sc['logit_f'], 6) if sc['logit_f'] is not None else '',
            'cot_input_tokens': r['cot_input_tokens'],
            'cot_output_tokens': r['cot_output_tokens'],
            'cot_finish_reason': r['cot_finish_reason'],
        })
    write_csv(cdir / 'self_verify_v1_source592_per_item.csv', list(src_item_rows[0].keys()), src_item_rows)

    # --- CSV 7: Per-item Target MetaMedQA 1,373 ---
    tgt_gold = {r['sample_id']: r['gold'] for r in read_jsonl(jdir / 'historical/target_gold.jsonl')}
    tgt_kinds = {r['sample_id']: r['official_kind'] for r in read_jsonl(jdir / 'historical/target_official_kinds.jsonl')}
    tgt_ledger = {r['sample_id']: r['category'] for r in read_jsonl(jdir / 'historical/unknown_review_ledger.jsonl')}
    tgt_refs = {r['sample_id']: r for r in read_jsonl(jdir / 'historical/target_reference_labels.jsonl')}
    tgt_preds = read_jsonl(pdir / 'self_verify_v1_target_metamedqa_predictions.jsonl')
    tgt_item_rows = []
    for r in tgt_preds:
        sid = r['sample_id']
        sc = extract_scores(r)
        plbl, pact = decide_label(r, mode=pol['mode'], score_key=pol['score_key'], threshold=pol['threshold'])
        ref = tgt_refs[sid]
        tgt_item_rows.append({
            'sample_id': sid,
            'gold': tgt_gold[sid],
            'official_kind': tgt_kinds[sid],
            'review_category': tgt_ledger.get(sid, ''),
            'native_label': r['native_label'] or 'ERROR',
            'primary_label': plbl or 'ERROR',
            'action': pact,
            'status': r['status'],
            'hist_A': ref['hist_A'] or 'ERROR',
            'hist_C': ref['hist_C'] or 'ERROR',
            'input_planning_D': ref['input_planning_D'] or 'ERROR',
            'recovery_E17': ref['recovery_E17'] or 'ERROR',
            'recal_T1_17': ref['recal_T1_17'] or 'ERROR',
            'bin_q': round(sc['bin_q'], 6) if sc['bin_q'] is not None else '',
            'bin_cot': round(sc['bin_cot'], 6) if sc['bin_cot'] is not None else '',
            'bin_avg': round(sc['bin_avg'], 6) if sc['bin_avg'] is not None else '',
            'logit_f': round(sc['logit_f'], 6) if sc['logit_f'] is not None else '',
            'cot_input_tokens': r['cot_input_tokens'],
            'cot_output_tokens': r['cot_output_tokens'],
            'cot_finish_reason': r['cot_finish_reason'],
        })
    write_csv(cdir / 'self_verify_v1_target_metamedqa_per_item.csv', list(tgt_item_rows[0].keys()), tgt_item_rows)

    # Sanity-check exported CSV counts against target_metrics.json
    tp_prim = sum(r['gold'] == 'F' and r['primary_label'] == 'F' for r in tgt_item_rows)
    fp_prim = sum(r['gold'] != 'F' and r['primary_label'] == 'F' for r in tgt_item_rows)
    ad_prim = sum(r['gold'] in 'ABCD' and r['primary_label'] == r['gold'] for r in tgt_item_rows)
    assert tp_prim == tm['primary_final']['unknown_recall']['numerator'] == 27
    assert fp_prim == tm['primary_final']['false_f']['numerator'] == 32
    assert ad_prim == tm['primary_final']['accuracy_ad']['numerator'] == 476

    # --- SHA-256 manifest across results/ and core code ---
    manifest = {}
    for base in ['results/json', 'results/csv', 'results/predictions', 'gemma_self_verify', 'gemma_input_planning', 'gemma_abstention', 'prompts']:
        for p in sorted((REPO_ROOT / base).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                manifest[str(p.relative_to(REPO_ROOT))] = sha256_file(p)
    (REPO_ROOT / 'results/manifest_sha256.json').write_text(
        json.dumps({'file_count': len(manifest), 'files': manifest}, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'Exported 7 CSVs and SHA-256 manifest ({len(manifest)} verified files). Target PRIMARY sanity: TP={tp_prim}/162, FF={fp_prim}/1211, AD={ad_prim}/1096.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from-workspace', action='store_true')
    ap.add_argument('--workspace', default='.')
    ap.add_argument('--self-verify-runs', default='runs/self_verify_v1')
    ap.add_argument('--input-planning-runs', default='runs/input_planning_v1')
    args = ap.parse_args()
    if args.from_workspace:
        clone_from_workspace(Path(args.workspace), Path(args.self_verify_runs), Path(args.input_planning_runs))
    export_all_csvs()


if __name__ == '__main__':
    main()
