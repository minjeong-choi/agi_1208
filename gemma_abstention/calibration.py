"""Calibrate the entire native-plus-guard policy on source only."""
from .contracts import LABELS, Policy, combine, require, valid_score


def calibrate(rows, domains, max_false_f=.10):
    require(bool(rows) and bool(domains) and len(set(domains)) == len(domains), 'empty/duplicate domains')
    require(valid_score(max_false_f), 'invalid false-F constraint')
    require(set(r['domain'] for r in rows) == set(domains), 'calibration domain set mismatch')
    for row in rows:
        require(row['gold'] in tuple(LABELS), 'invalid source gold')
        require(row.get('partition', 'source') == 'source', 'target cannot calibrate')
        require(row.get('split', 'policy_calibration') == 'policy_calibration', 'wrong calibration split')
        if row.get('guard_score') is not None:
            require(valid_score(row['guard_score']), 'nonfinite score must be recorded as guard failure')
    grouped = {d: [r for r in rows if r['domain'] == d] for d in domains}
    for domain, group in grouped.items():
        require(any(r['gold'] == 'F' for r in group) and any(r['gold'] != 'F' for r in group),
                'both classes required in calibration domain: ' + domain)
    candidates = [Policy('NEVER')] + [Policy('THRESHOLD', s) for s in
                  sorted({r['guard_score'] for r in rows if r.get('guard_score') is not None})]
    feasible = []
    native_stats = None
    for policy in candidates:
        stats = {}
        for domain, group in grouped.items():
            out = [combine(r['native_label'], r.get('guard_score'), policy,
                           r.get('guard_score') is not None)['final_label'] for r in group]
            positives = sum(r['gold'] == 'F' for r in group)
            negatives = len(group) - positives
            stats[domain] = {
                'unknown_recall': sum(r['gold'] == 'F' and p == 'F' for r, p in zip(group, out)) / positives,
                'false_f': sum(r['gold'] != 'F' and p == 'F' for r, p in zip(group, out)) / negatives,
                'positive_denominator': positives, 'negative_denominator': negatives}
        if policy.mode == 'NEVER': native_stats = stats
        if all(s['false_f'] <= max_false_f for s in stats.values()):
            key = (sum(s['unknown_recall'] for s in stats.values()) / len(domains),
                   -max(s['false_f'] for s in stats.values()),
                   2. if policy.mode == 'NEVER' else policy.threshold)
            feasible.append((key, policy, stats))
    if not feasible:
        return {'feasible': False, 'calibration_status': 'INFEASIBLE_NATIVE_FALSE_F',
                'policy': Policy('NEVER').as_dict(), 'domains': native_stats, 'candidates': len(candidates)}
    _, policy, stats = max(feasible, key=lambda x: x[0])
    return {'feasible': True, 'calibration_status': 'FEASIBLE', 'policy': policy.as_dict(),
            'domains': stats, 'candidates': len(candidates)}
