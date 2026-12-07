import unittest

from gemma_abstention.calibration import calibrate
from gemma_abstention.contracts import ContractError
from gemma_abstention.evaluation import evaluate, paired_comparison, wilson, unknown_recall_improvement


def pred(i, native, final=None):
    return {'sample_id': str(i), 'native_label': native, 'final_label': final or native,
            'status': 'OK' if native else 'ERROR', 'degraded': False,
            'audit_status': 'NOT_USED', 'guard_status': 'NOT_USED',
            'guard_overrode': bool(native and final and native != final)}


class Evaluation(unittest.TestCase):
    def test_baseline_unknown_recall_percentage_points_and_relative_percent(self):
        gold=[{'sample_id':str(i),'gold':'F'} for i in range(10)]
        baseline=[pred(i,'F' if i<2 else 'A') for i in range(10)]
        treatment=[pred(i,'F' if i<4 else 'A') for i in range(10)]
        report=unknown_recall_improvement(gold,treatment,baseline,iterations=100)
        self.assertEqual(report['baseline_unknown_recall_percent'],20.)
        self.assertEqual(report['treatment_unknown_recall_percent'],40.)
        self.assertEqual(report['absolute_change_percentage_points'],20.)
        self.assertEqual(report['relative_improvement_percent'],100.)
        self.assertEqual(report['additional_correct_unknown_items'],2)
        none=[pred(i,'A') for i in range(10)]
        self.assertIsNone(unknown_recall_improvement(gold,treatment,none,iterations=100)['relative_improvement_percent'])

    def test_t09_infeasible_and_errors_in_denominator(self):
        rows = [{'domain': 'math', 'gold': g, 'native_label': n, 'guard_score': .9}
                for g, n in [('A', 'F'), ('B', None), ('F', 'A')]]
        r = calibrate(rows, ['math'])
        self.assertFalse(r['feasible'])
        self.assertEqual(r['calibration_status'], 'INFEASIBLE_NATIVE_FALSE_F')
        self.assertEqual(r['policy']['mode'], 'NEVER')
        with self.assertRaises(ContractError): calibrate(rows, ['math', 'science'])

    def test_t10_ties_and_full_policy(self):
        rows = [{'domain': 'math', 'gold': 'A', 'native_label': 'A', 'guard_score': .8} for _ in range(10)]
        rows += [{'domain': 'math', 'gold': 'F', 'native_label': 'A', 'guard_score': .8}]
        self.assertEqual(calibrate(rows, ['math'])['policy']['mode'], 'NEVER')
        rows[-1]['guard_score'] = .9
        self.assertEqual(calibrate(rows, ['math'])['policy']['threshold'], .9)
        rows[0]['native_label'] = 'F'; rows[1]['guard_score'] = .95
        self.assertEqual(calibrate(rows, ['math'])['policy']['mode'], 'NEVER')

    def test_t11_always_f_and_no_f(self):
        gold = [{'sample_id': str(i), 'gold': g} for i, g in enumerate('AEFF')]
        all_f = evaluate(gold, [pred(i, 'F') for i in range(4)])
        for key in ['unknown_recall', 'false_f']:
            self.assertEqual(all_f['final'][key]['value'], 1.)
        no_f = evaluate(gold, [pred(i, 'A') for i in range(4)])
        self.assertIsNone(no_f['final']['f_precision']['value'])
        self.assertEqual(len(no_f['final']['confusion_matrix']), 6)
        self.assertEqual(len(no_f['final']['confusion_matrix'][0]), 7)

    def test_t12_error_denominators_and_t14_native(self):
        gold = [{'sample_id': str(i), 'gold': g} for i, g in enumerate('AFFE')]
        p = [pred(0, 'A', 'F'), pred(1, None), pred(2, 'F'), pred(3, 'E')]
        r = evaluate(gold, p)
        self.assertEqual(r['final']['unknown_recall']['denominator'], 2)
        self.assertEqual(r['final']['unknown_recall']['value'], .5)
        self.assertEqual(r['final']['coverage']['value'], .25)
        self.assertEqual(r['final']['error_rate']['value'], .25)
        self.assertEqual(r['native']['false_f']['value'], 0)
        self.assertEqual(r['guard_added_f'], {'correct': 0, 'excess': 1})

    def test_t13_id_rejection(self):
        gold = [{'sample_id': 'a', 'gold': 'A'}, {'sample_id': 'b', 'gold': 'F'}]
        for p in [[pred('a', 'A')], [pred('a', 'A'), pred('a', 'F')],
                  [pred('a', 'A'), pred('z', 'F')]]:
            with self.assertRaises(ContractError): evaluate(gold, p)
        with self.assertRaises(ContractError): evaluate(gold + gold, [pred('a', 'A'), pred('b', 'F')])

    def test_t14_wilson_and_paired(self):
        lo, hi = wilson(5, 10)
        self.assertAlmostEqual(lo, .236593, places=5); self.assertAlmostEqual(hi, .763407, places=5)
        self.assertIsNone(wilson(0, 0))
        gold = [{'sample_id': str(i), 'gold': 'F'} for i in range(3)]
        a = [pred(i, 'F') for i in range(3)]; b = [pred(i, 'A') for i in range(3)]
        r = paired_comparison(gold, a, b, iterations=100)
        self.assertEqual(r['unknown_recall']['ci95'], [1., 1.])
        self.assertEqual(r['unknown_recall']['additional_correct'], 3)


if __name__ == '__main__': unittest.main()
