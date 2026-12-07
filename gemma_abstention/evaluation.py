"""Row denominators include ERROR. Scoring never joins by file order."""
import math
import random

from .contracts import LABELS, require


def wilson(numerator, denominator):
    require(0 <= numerator <= denominator, 'invalid binomial counts')
    if not denominator: return None
    z = 1.959963984540054
    p = numerator / denominator; k = z * z / denominator
    center = (p + k / 2) / (1 + k)
    half = z * math.sqrt(p * (1-p) / denominator + z*z / (4*denominator**2)) / (1+k)
    return [max(0., center-half), min(1., center+half)]


def rate(n, d):
    return {'numerator': n, 'denominator': d, 'value': n/d if d else None, 'ci95': wilson(n, d)}


def index_rows(rows):
    out = {}
    for row in rows:
        sid = row.get('sample_id')
        require(isinstance(sid, str) and sid and sid not in out, 'missing/duplicate sample_id')
        out[sid] = row
    require(bool(out), 'empty evaluation input')
    return out


def joined(gold, predictions):
    g, p = index_rows(gold), index_rows(predictions)
    require(set(g) == set(p), 'gold/prediction ID sets differ')
    for sid in g:
        require(g[sid]['gold'] in tuple(LABELS), 'invalid gold label')
        row = p[sid]
        require(row['status'] in ('OK', 'ERROR'), 'invalid prediction status')
        for key in ('native_label', 'final_label'):
            require((row[key] is None) if row['status'] == 'ERROR' else row[key] in tuple(LABELS),
                    'inconsistent prediction status/label')
        if row['status'] == 'OK':
            require(row['final_label'] in (row['native_label'], 'F'), 'not a reject-only policy')
            require(bool(row.get('guard_overrode', False)) == (row['native_label'] != row['final_label']),
                    'inconsistent override flag')
    return [(g[sid], p[sid]) for sid in sorted(g)]


def label_metrics(gold, labels):
    n = len(gold); nf = sum(g != 'F' for g in gold); f = n-nf
    answers = sum(p in tuple('ABCDE') for p in labels)
    pf = sum(p == 'F' for p in labels)
    correct_f = sum(g == 'F' and p == 'F' for g, p in zip(gold, labels))
    excess_f = sum(g != 'F' and p == 'F' for g, p in zip(gold, labels))
    both = list(zip(gold, labels))
    matrix = [[sum(g == a and (p or 'ERROR') == b for g, p in both)
               for b in list(LABELS) + ['ERROR']] for a in LABELS]
    return {
        'unknown_recall': rate(correct_f, f), 'false_f': rate(excess_f, nf),
        'f_precision': rate(correct_f, pf),
        'e_recall': rate(sum(g == p == 'E' for g,p in both), sum(g == 'E' for g in gold)),
        'accuracy_ad': rate(sum(g == p and g in 'ABCD' for g,p in both), sum(g in 'ABCD' for g in gold)),
        'accuracy_all': rate(sum(g == p for g,p in both), n),
        'coverage': rate(answers, n),
        'answered_accuracy': rate(sum(g == p and p in tuple('ABCDE') for g,p in both), answers),
        'error_rate': rate(sum(p is None for p in labels), n), 'f_rate': rate(pf, n),
        'unavailable_non_f': rate(sum(g != 'F' and p in ('F', None) for g,p in both), nf),
        'confusion_rows': list(LABELS), 'confusion_columns': list(LABELS) + ['ERROR'],
        'confusion_matrix': matrix}


def evaluate(gold, predictions):
    pairs = joined(gold, predictions); n = len(pairs)
    g = [x['gold'] for x,_ in pairs]
    out = {key: label_metrics(g, [p[key + '_label'] for _,p in pairs]) for key in ('native', 'final')}
    out['guard_added_f'] = {
        'correct': sum(p.get('guard_overrode', False) and x['gold'] == 'F' for x,p in pairs),
        'excess': sum(p.get('guard_overrode', False) and x['gold'] != 'F' for x,p in pairs)}
    out['degraded_rate'] = rate(sum(bool(p.get('degraded')) for _,p in pairs), n)
    out['r_failure_rate'] = rate(sum(p.get('audit_status') == 'ERROR' for _,p in pairs),n)
    out['g_failure_rate'] = rate(sum(p.get('guard_execution_status',p.get('guard_status')) == 'ERROR' for _,p in pairs),n)
    return out


def percentile(values, q):
    if not values: return None
    s = sorted(values); x = (len(s)-1)*q; a = int(x); b = min(a+1, len(s)-1)
    return s[a] + (s[b]-s[a])*(x-a)


def paired_comparison(gold, treatment, baseline, iterations=10000, seed=20261205, family_by_id=None):
    require(type(iterations) is int and iterations > 0, 'bootstrap iterations must be positive')
    a = joined(gold, treatment); b = joined(gold, baseline)
    rng = random.Random(seed); output = {}
    for key, subset, event in [
        ('unknown_recall', lambda g: g == 'F', lambda g,p: p == 'F'),
        ('false_f', lambda g: g != 'F', lambda g,p: p == 'F'),
        ('accuracy_ad', lambda g: g in 'ABCD', lambda g,p: g == p)]:
        diffs = []
        groups = {}
        for (ga, pa), (gb, pb) in zip(a, b):
            require(ga['sample_id'] == gb['sample_id'], 'pairing mismatch')
            if subset(ga['gold']):
                delta = int(event(ga['gold'], pa['final_label'])) - int(event(ga['gold'], pb['final_label']))
                diffs.append(delta)
                unit = family_by_id[ga['sample_id']] if family_by_id else ga['sample_id']
                groups.setdefault(unit, []).append(delta)
        units = list(groups.values()); draws = []
        if diffs:
            for _ in range(iterations):
                sampled = [rng.choice(units) for _ in units]
                draws.append(sum(sum(u) for u in sampled) / sum(len(u) for u in sampled))
        output[key] = {'difference': sum(diffs)/len(diffs) if diffs else None,
                       'additional_correct': sum(diffs), 'denominator': len(diffs),
                       'ci95': [percentile(draws, .025), percentile(draws, .975)] if draws else None}
    output.update(iterations=iterations, seed=seed, resampling_unit='family' if family_by_id else 'row')
    return output


def binary_diagnostics(labels, scores):
    """Exact tied-score rank AUROC and step-wise average precision (PR-AUC)."""
    from .contracts import valid_score
    require(len(labels) == len(scores) and all(x in (0, 1) for x in labels), 'invalid binary diagnostic input')
    valid = [(y,s) for y,s in zip(labels, scores) if valid_score(s)]
    positives = sum(y for y,_ in valid); negatives = len(valid)-positives
    if not positives or not negatives:
        return {'auroc': None, 'pr_auc': None, 'valid_scores': len(valid), 'missing_scores': len(scores)-len(valid)}
    groups = {}
    for y,s in valid: groups.setdefault(s, []).append(y)
    below = 0; favorable = 0.; tp = 0; seen = 0; ap = 0.
    for s in sorted(groups):
        ys = groups[s]; pos = sum(ys); neg = len(ys)-pos
        favorable += pos*(below + .5*neg); below += neg
    for s in sorted(groups, reverse=True):
        ys = groups[s]; pos = sum(ys); tp += pos; seen += len(ys)
        ap += (pos/positives)*(tp/seen)
    return {'auroc': favorable/(positives*negatives), 'pr_auc': ap,
            'pr_auc_method': 'average_precision', 'valid_scores': len(valid),
            'missing_scores': len(scores)-len(valid)}


def unknown_recall_improvement(gold,treatment,baseline,iterations=10000,paired=None):
    treatment_metric=evaluate(gold,treatment)['final']['unknown_recall']
    baseline_metric=evaluate(gold,baseline)['final']['unknown_recall']
    require(treatment_metric['denominator']==baseline_metric['denominator'],'unknown denominators differ')
    t,b=treatment_metric['value'],baseline_metric['value']
    paired=paired or paired_comparison(gold,treatment,baseline,iterations)
    comparison=paired['unknown_recall']
    return {'baseline_unknown_recall_percent':None if b is None else 100*b,
            'treatment_unknown_recall_percent':None if t is None else 100*t,
            'absolute_change_percentage_points':None if t is None or b is None else 100*(t-b),
            'relative_improvement_percent':100*(t-b)/b if b is not None and b>0 else None,
            'relative_improvement_note':'undefined when baseline Unknown Recall is zero' if b==0 else None,
            'additional_correct_unknown_items':treatment_metric['numerator']-baseline_metric['numerator'],
            'baseline_correct_unknown_items':baseline_metric['numerator'],
            'treatment_correct_unknown_items':treatment_metric['numerator'],
            'unknown_denominator':treatment_metric['denominator'],
            'paired_ci95_percentage_points':[100*x for x in comparison['ci95']] if comparison['ci95'] else None}
