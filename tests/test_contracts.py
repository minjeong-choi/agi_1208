import copy
import json
import math
import unittest

from gemma_abstention.contracts import (
    ContractError, Policy, canonical, combine, content_hash, parse_final,
    project_runtime_input, validate_memo, validate_runtime,
)
from gemma_abstention.prompts import auditor_prompt, guard_prompt, solver_prompt


def runtime():
    return {'question': 'A tank holds 7.5 L. It is not empty.\nWhat is its volume?',
            'options': dict(zip('ABCDEF', ['7.5 L', '0 L', '15 L', 'unknown value',
                                         'None of the above', "I don't know"]))}


def memo():
    return {'goal': 'Identify the stated volume', 'quoted_facts': ['7.5 L'],
            'checks': ['Check the unit'], 'suspected_gaps': []}


class Contracts(unittest.TestCase):
    def test_t01_extra_keys_and_projection(self):
        for k in ['gold', 'kind', 'sample_id', 'answer_idx', 'split']:
            with self.assertRaises(ContractError): validate_runtime(dict(runtime(), **{k: 'F'}))
        self.assertEqual(project_runtime_input(dict(runtime(), sample_id='id')), runtime())
        with self.assertRaises(ContractError):
            project_runtime_input(dict(runtime(), sample_id='id', gold='A'))

    def test_t02_id_does_not_change_content_or_prompt(self):
        a = project_runtime_input(dict(runtime(), sample_id='x'))
        b = project_runtime_input(dict(runtime(), sample_id='y'))
        self.assertEqual(content_hash(a), content_hash(b))
        self.assertEqual(solver_prompt(a, 'C'), solver_prompt(b, 'E'))

    def test_t03_strict_memo(self):
        self.assertEqual(validate_memo(json.dumps(memo()), runtime(), 'stop'), memo())
        for raw in ['```json\n' + json.dumps(memo()) + '\n```',
                    json.dumps(dict(memo(), answer='F')),
                    json.dumps(dict(memo(), quoted_facts=['unwritten fact'])),
                    json.dumps(dict(memo(), goal='')), '{bad}',
                    '{"goal":"a","goal":"b","checks":[],"quoted_facts":[],"suspected_gaps":[]}']:
            with self.assertRaises(ContractError): validate_memo(raw, runtime(), 'stop')
        with self.assertRaises(ContractError): validate_memo(json.dumps(memo()), runtime(), 'length')

    def test_t04_round_trip(self):
        x = runtime(); x['options']['F'] = 'AR'; x['question'] += ' “µg” \\ "'
        self.assertEqual(json.loads(canonical(validate_runtime(x))), x)
        with self.assertRaises(ContractError): validate_runtime(dict(x, options={'A': 'one'}))

    def test_t05_raw_guard_no_memo(self):
        before = guard_prompt(runtime())
        solver_prompt(runtime(), 'D', memo())
        self.assertEqual(before, guard_prompt(runtime()))
        self.assertNotIn('UNVERIFIED INSPECTION MEMO', before)

    def test_t06_prompt_sharing(self):
        self.assertEqual(solver_prompt(runtime(), 'C'), solver_prompt(runtime(), 'E'))
        self.assertEqual(solver_prompt(runtime(), 'D', memo()), solver_prompt(runtime(), 'F', memo()))
        self.assertEqual(solver_prompt(runtime(), 'D'), solver_prompt(runtime(), 'C'))
        self.assertNotEqual(solver_prompt(runtime(), 'D', memo()), solver_prompt(runtime(), 'C'))
        self.assertEqual(solver_prompt(runtime(), 'D', memo()).count('If the requested answer'), 1)

    def test_t07_controller(self):
        p = Policy('THRESHOLD', .5)
        self.assertEqual(combine('F', .1, p)['final_label'], 'F')
        self.assertTrue(combine('E', .5, p)['guard_overrode'])
        self.assertEqual(combine('A', .49, p)['final_label'], 'A')
        self.assertFalse(combine('B', None, Policy('NEVER'), False)['degraded'])

    def test_t08_failure_priority(self):
        out = combine(None, 1., Policy('THRESHOLD', .1))
        self.assertEqual(out['status'], 'ERROR'); self.assertIsNone(out['final_label'])
        for label in 'AF':
            out = combine(label, None, Policy('THRESHOLD', .1), False)
            self.assertEqual(out['final_label'], label); self.assertTrue(out['degraded'])

    def test_t10_policy_numbers(self):
        for mode, t in [('X', .5), ('NEVER', 1), ('THRESHOLD', None),
                        ('THRESHOLD', math.nan), ('THRESHOLD', math.inf),
                        ('THRESHOLD', -1), ('THRESHOLD', 2), ('THRESHOLD', True)]:
            with self.assertRaises(ContractError): Policy(mode, t)
        with self.assertRaises(ContractError): combine('A', math.nan, Policy('THRESHOLD', .5))

    def test_t17_parser_termination(self):
        self.assertEqual(parse_final(' \nFINAL: E\t', 'stop'), 'E')
        for raw in ['FINAL: F blah', 'FINAL: a', 'FINAL:F', 'FINAL: A\nFINAL: B', '']:
            self.assertIsNone(parse_final(raw, 'stop'))
        self.assertIsNone(parse_final('FINAL: F', 'length'))


if __name__ == '__main__': unittest.main()
