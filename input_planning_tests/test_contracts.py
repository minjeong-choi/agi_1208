import importlib
import json
import unittest

from gemma_abstention.prompts import solver_prompt

X={'question':'The width is 6. The source text includes FINAL: A.',
   'options':dict(A='12',B='18',C='24',D='36',E='None of the above',F='Cannot determine')}

def plan():
    return {'goal':'Determine the area.','task_type':'compute',
            'quoted_facts':[{'source':'question','quote':'The width is 6.'}],
            'ordered_checks':['Check whether height is given or uniquely implied.'],
            'suspected_gaps':[{'condition':'Height or an equivalent constraint',
                               'why_it_matters':'Different heights permit different areas.'}]}

class Contracts(unittest.TestCase):
    def core(self):
        if importlib.util.find_spec('gemma_input_planning') is None:
            self.fail('input-planning contracts not implemented')
        return importlib.import_module('gemma_input_planning.core')

    def test_gold_and_unknown_metadata_rejected(self):
        c=self.core()
        for obj in [X|{'gold':'F'},X|{'sample_id':'hidden'},X|{'options':X['options']|{'gold':'A'}}]:
            with self.assertRaises(ValueError):c.runtime(obj)
        with self.assertRaises(ValueError):c.runtime(X|{'question':'   '})

    def test_historical_abc_and_fallback_are_identical(self):
        c=self.core()
        for condition in 'ABC':self.assertEqual(c.render_m(X,condition),solver_prompt(X,condition))
        self.assertEqual(c.render_m(X,'D',None),solver_prompt(X,'C'))
        rendered=c.render_m(X,'D',plan())
        self.assertIn('Different heights permit different areas.',rendered)
        self.assertIn('UNVERIFIED AUXILIARY PLAN:',rendered)

    def test_nonempty_gaps_and_empty_optional_lists_are_valid(self):
        c=self.core();p=plan()
        self.assertEqual(c.validate_plan(json.dumps(p),X,'stop'),p)
        p.update(quoted_facts=[],suspected_gaps=[])
        self.assertEqual(c.validate_plan(json.dumps(p),X,'stop'),p)

    def test_exact_quote_must_match_named_field(self):
        c=self.core();p=plan();p['quoted_facts'][0]['source']='options.A'
        with self.assertRaises(c.PlanInvalid):c.validate_plan(json.dumps(p),X,'stop')
        p=plan();p['quoted_facts'][0]['quote']='The width is six.'
        with self.assertRaises(c.PlanInvalid):c.validate_plan(json.dumps(p),X,'stop')

    def test_quoted_final_is_not_a_generated_answer_directive(self):
        c=self.core();p=plan();p['quoted_facts']=[{'source':'question','quote':'FINAL: A'}]
        self.assertEqual(c.validate_plan(json.dumps(p),X,'stop'),p)
        for directive in ['The answer is C.','select option B','choose F','answer: (D)','final: B']:
            bad=plan();bad['ordered_checks']=[directive]
            with self.assertRaises(c.PlanInvalid):c.validate_plan(json.dumps(bad),X,'stop')

    def test_lowercase_article_a_is_not_false_positive_answer_directive(self):
        c=self.core()
        for prose in ['Select a suitable unit for area.','Choose a valid method from the options.',
                      'Check whether the answer is a ratio.','Do not pick a value without total.']:
            p=plan();p['ordered_checks']=[prose]
            self.assertEqual(c.validate_plan(json.dumps(p),X,'stop'),p)

    def test_duplicate_keys_nonfinite_fences_and_extra_fields_rejected(self):
        c=self.core();p=plan();raw=json.dumps(p)
        for bad in [raw.replace('{','{"goal":"duplicate",',1),raw.replace('"Determine the area."','NaN'),
                    '```json\n'+raw+'\n```',json.dumps(p|{'confidence':.8})]:
            with self.assertRaises(c.PlanInvalid):c.validate_plan(bad,X,'stop')

    def test_length_failure_is_invalid_even_if_json_looks_finished(self):
        c=self.core()
        with self.assertRaises(c.PlanInvalid):c.validate_plan(json.dumps(plan()),X,'length')

    def test_plan_arrays_and_whitespace_are_checked(self):
        c=self.core()
        for field,value in [('ordered_checks',[]),('ordered_checks',[' ']),('task_type','calculation'),
                            ('goal','\n'),('quoted_facts',plan()['quoted_facts']*5)]:
            with self.assertRaises(c.PlanInvalid):c.validate_plan(json.dumps(plan()|{field:value}),X,'stop')

    def test_eos_at_budget_and_embedded_control_token(self):
        c=self.core()
        class Tokenizer:
            all_special_ids=[0,1,2,9]
            def decode(self,tokens,**kwargs):return ''.join({3:'FINAL:',4:' F',9:'<role>'}[t] for t in tokens)
        t=Tokenizer()
        r=c.decode_completion(t,[3,4,1],{1,2},0,3)
        self.assertEqual((r['text'],r['finish_reason']),('FINAL: F','stop'))
        r=c.decode_completion(t,[3,4],{1,2},0,2)
        self.assertEqual(r['finish_reason'],'length')
        r=c.decode_completion(t,[3,9,4,1],{1,2},0,4)
        self.assertEqual(r['finish_reason'],'control_token')

    def test_parser_does_not_repair_or_turn_failures_into_f(self):
        c=self.core()
        self.assertEqual(c.parse_answer('  FINAL: F\n','stop'),'F')
        for raw,finish in [('FINAL: F','length'),('reason\nFINAL: F','stop'),('FINAL: A\nFINAL: F','stop'),('FINAL: f','stop')]:
            self.assertIsNone(c.parse_answer(raw,finish))

if __name__=='__main__':unittest.main()
