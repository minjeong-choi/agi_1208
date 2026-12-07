import importlib
import json
import tempfile
import unittest
from pathlib import Path
from test_contracts import X,plan

class Fake:
    def __init__(self,s=None,m=None,overflow=None):
        self.calls=[];self.s=s or {'text':json.dumps(plan()),'finish_reason':'stop'}
        self.m=m or {'text':'FINAL: B','finish_reason':'stop'};self.overflow=overflow
    def prepare(self,role,prompt,budget):
        return {'rendered':prompt,'input_tokens':100,'fits':not(self.overflow=='S' and role=='S')
                and not(self.overflow=='D' and 'UNVERIFIED AUXILIARY PLAN:' in prompt),
                'context_limit':10000}
    def generate(self,role,prepared,budget):
        self.calls.append(role)
        return (self.s if role=='S' else self.m)|{'input_tokens':100,'generated_tokens':30,
                   'latency_s':2 if role=='S' else .5,'peak_vram_bytes':10,'status':'OK'}

class RunnerTests(unittest.TestCase):
    def runner(self):
        if importlib.util.find_spec('gemma_input_planning.runner') is None:self.fail('paired runner not implemented')
        return importlib.import_module('gemma_input_planning.runner')
    def run_pair(self,fake,folder):
        m=self.runner();store=m.CallStore(Path(folder),'test-contract')
        return m.evaluate_pair(X|{'sample_id':'x'},fake,store,{'candidate':'P0','s_budget':512,'m_budget':16})
    def test_invalid_s_reuses_exact_c_but_preserves_failed_cost(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fake(s={'text':'not json','finish_reason':'stop'})
            c,r=self.run_pair(f,d)
            self.assertEqual(f.calls,['M','S'])
            self.assertEqual(c['final_label'],r['final_label'])
            self.assertEqual(c['m_call_id'],r['m_call_id'])
            self.assertTrue(r['cache_reused']);self.assertFalse(r['plan_applied'])
            self.assertEqual(r['s_latency_s'],2)
            self.assertEqual(r['m_actual_latency_s'],0)
            self.assertEqual(r['m_reference_latency_s'],.5)
    def test_fallback_preserves_c_error(self):
        with tempfile.TemporaryDirectory() as d:
            c,r=self.run_pair(Fake(s={'text':'bad','finish_reason':'length'},m={'text':'FINAL: F','finish_reason':'length'}),d)
            self.assertEqual((c['status'],r['status']),('ERROR','ERROR'))
            self.assertIsNone(r['final_label'])
    def test_valid_plan_with_overflow_keeps_validation_separate(self):
        with tempfile.TemporaryDirectory() as d:
            c,r=self.run_pair(Fake(overflow='D'),d)
            self.assertTrue(r['validation_pass']);self.assertFalse(r['plan_applied'])
            self.assertEqual(r['failure_reason'],'plan_context_overflow')
    def test_success_calls_solver_again_and_never_changes_native_label(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fake();c,r=self.run_pair(f,d)
            self.assertEqual(f.calls,['M','S','M'])
            self.assertTrue(r['plan_applied']);self.assertFalse(r['cache_reused'])
            self.assertEqual(r['native_label'],r['final_label'])
    def test_resume_reuses_committed_calls_without_regenerating(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fake();first=self.run_pair(f,d)
            f2=Fake();second=self.run_pair(f2,d)
            self.assertEqual(f2.calls,[])
            self.assertEqual(first[1]['final_label'],second[1]['final_label'])
    def test_s_context_overflow_does_not_call_planner(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fake(overflow='S');c,r=self.run_pair(f,d)
            self.assertEqual(f.calls,['M'])
            self.assertFalse(r['planner_called']);self.assertEqual(r['s_latency_s'],0)

if __name__=='__main__':unittest.main()
