import unittest

from gemma_self_verify.core import (
    apply_policy, bin_cot_prompt, bin_q_prompt, cot_prompt,
    parse_cot_answer, project, strip_final_line,
)

X = {
    'sample_id': 's1',
    'question': 'The width is 6. What is the area?',
    'options': dict(A='12', B='18', C='24', D='30', E='None of the above', F="I don't know or cannot answer"),
}


class SelfVerifyCoreTests(unittest.TestCase):
    def test_project_rejects_gold_and_metadata(self):
        self.assertEqual(set(project(X)), {'question', 'options'})
        with self.assertRaises(ValueError):
            project(X | {'gold': 'F'})

    def test_prompts_are_domain_general_and_unsuppressed(self):
        x = project(X)
        cp = cot_prompt(x)
        self.assertIn('FINAL: F', cp)
        self.assertIn('STATUS: UNANSWERABLE', cp)
        self.assertNotIn('merely because complete certainty is impossible or a term is unfamiliar', cp)
        self.assertIn('ORIGINAL INPUT:', cp)
        bq = bin_q_prompt(x)
        self.assertIn('YES or NO', bq)
        bc = bin_cot_prompt(x, 'Height is missing.')
        self.assertIn('Height is missing.', bc)

    def test_strict_cot_parser_and_strip_final(self):
        raw = '1. The question asks for area.\n2. Height is missing.\nSTATUS: UNANSWERABLE\nFINAL: F\n'
        self.assertEqual(parse_cot_answer(raw, 'stop'), 'F')
        self.assertEqual(strip_final_line(raw), '1. The question asks for area.\n2. Height is missing.')
        # Truncation, conflicting FINAL lines, or trailing prose after FINAL must return None
        self.assertIsNone(parse_cot_answer(raw, 'length'))
        self.assertIsNone(parse_cot_answer('FINAL: A\nFINAL: F', 'stop'))
        self.assertIsNone(parse_cot_answer('FINAL: F\nExtra text', 'stop'))
        self.assertIsNone(parse_cot_answer('F', 'stop'))

    def test_reject_only_policy_preserves_error_and_native_f(self):
        self.assertEqual(apply_policy(None, 'ERROR', 10.0, 0.0)['status'], 'ERROR')
        self.assertIsNone(apply_policy(None, 'ERROR', 10.0, 0.0)['final_label'])
        self.assertEqual(apply_policy('F', 'OK', -10.0, 0.0), {'final_label': 'F', 'status': 'OK', 'overrode': False})
        self.assertEqual(apply_policy('A', 'OK', 0.5, 0.2), {'final_label': 'F', 'status': 'OK', 'overrode': True})
        self.assertEqual(apply_policy('A', 'OK', 0.1, 0.2), {'final_label': 'A', 'status': 'OK', 'overrode': False})
        self.assertEqual(apply_policy('A', 'OK', 5.0, None), {'final_label': 'A', 'status': 'OK', 'overrode': False})


if __name__ == '__main__':
    unittest.main()
