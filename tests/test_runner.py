import json
import tempfile
import unittest
from pathlib import Path

from gemma_abstention.contracts import ContractError, Policy, content_hash
from gemma_abstention.data import make_records
from gemma_abstention.runner import Runner, default_plan
from gemma_abstention.backend import Completion, InferenceFailure, terminal_completion, select_gpu, verified_local_snapshot, resolve_snapshot
from test_contracts import runtime, memo


class FakeBackend:
    """Deterministic test backend; not Gemma and never accepted by a primary lock."""
    def __init__(self, bad_memo=False, guard_failure=False, bad_m=False, memo_extra=0):
        self.contract = {'experiment_kind': 'synthetic', 'revision': 'fixture', 'template_hash': 'fixture'}
        self.role = None; self.calls = []; self.bad_memo = bad_memo
        self.guard_failure = guard_failure; self.bad_m = bad_m; self.memo_extra = memo_extra

    def activate(self, role): self.role = role
    def close(self): self.role = None
    def render(self, prompt): return '<user>'+prompt+'<model>'
    def token_count(self, rendered):
        return len(rendered)//4 + (self.memo_extra if 'UNVERIFIED INSPECTION MEMO' in rendered else 0)
    def generate(self, rendered, max_new_tokens):
        self.calls.append((self.role, rendered))
        text = ('invalid' if self.bad_memo else json.dumps(memo())) if self.role == 'R' else 'FINAL: A'
        return Completion(text, 'length' if self.bad_m and self.role == 'M' else 'stop', 20, 9, .01, 0)
    def feature(self, rendered):
        self.calls.append(('G', rendered))
        if self.guard_failure: raise InferenceFailure('G_OOM')
        return [0., 1.], {'latency_s': .005, 'prefill_tokens': 20, 'peak_vram_bytes': 0}


def policies(): return {f'{condition}-{seed}': Policy('THRESHOLD', .5) for condition in 'EF' for seed in [17,29,43]}
def scorers(): return {seed: (lambda h: .8) for seed in [17,29,43]}


class RunnerTests(unittest.TestCase):
    def test_auditor_batches_cache_unique_inputs_and_preserve_fallback(self):
        class BatchBackend(FakeBackend):
            auditor_batch_size=2
            def __init__(self):
                super().__init__(bad_memo=True); self.batches=[]
            def generate_batch(self,texts,budget):
                self.batches.append(list(texts))
                return [super(BatchBackend,self).generate(text,budget) for text in texts]
        with tempfile.TemporaryDirectory() as tmp:
            x=runtime(); y=runtime(); y['question']='Different source question'
            inputs,_=make_records([x,x,y]);backend=BatchBackend()
            runner=Runner(backend,tmp,plan=default_plan()[:4]);out=runner.run(inputs)
            self.assertEqual([len(b) for b in backend.batches],[2])
            self.assertTrue(all(r['audit_status']=='ERROR' for r in out['D']))
            self.assertEqual([r['solver_cache_key'] for r in out['C']],[r['solver_cache_key'] for r in out['D']])
            self.assertEqual(runner.run(inputs),out)
            self.assertEqual(len(backend.batches),1)

    def test_4b_revision_verified_before_nested_text_config(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp)/'models--google--gemma-3-4b-it'; path=repo/'snapshots'/('a'*40)
            path.mkdir(parents=True); (repo/'blobs').mkdir()
            data=b'fixture-weights'; digest=hashlib.sha256(data).hexdigest()
            (repo/'blobs'/digest).write_bytes(data); (path/'model.safetensors').symlink_to(repo/'blobs'/digest)
            spec={'id':'google/gemma-3-4b-it','revision':'a'*40,'tokenizer_revision':'a'*40,'local_path':None}
            calls=[]
            def download(**kw): calls.append(kw); return str(path)
            location,hashes=resolve_snapshot(spec,{'cache_dir':tmp,'local_files_only':True},download)
            self.assertEqual(location,str(path)); self.assertEqual(hashes['model.safetensors'],digest)
            self.assertEqual(calls[0]['revision'],'a'*40)

    def test_nonfinite_feature_and_simultaneous_failure(self):
        from gemma_abstention.evaluation import evaluate
        class NanBackend(FakeBackend):
            def feature(self, rendered): return [float('nan')], {'latency_s':0.,'prefill_tokens':1,'peak_vram_bytes':0}
        with tempfile.TemporaryDirectory() as tmp:
            _,out = self.run_one(tmp, NanBackend())
            self.assertEqual(out['F-17'][0]['final_label'],'A')
            self.assertTrue(out['F-17'][0]['degraded'])
        with tempfile.TemporaryDirectory() as tmp:
            _,out = self.run_one(tmp, FakeBackend(bad_m=True,guard_failure=True))
            p=out['F-17']; gold=[{'sample_id':p[0]['sample_id'],'gold':'A'}]
            self.assertEqual(evaluate(gold,p)['g_failure_rate']['value'],1.)

    def test_wrong_local_model_or_revision_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'models--google--gemma-3-1b-it'/'snapshots'/('a'*40)
            path.mkdir(parents=True)
            spec = {'id':'google/gemma-3-4b-it','revision':'b'*40,'tokenizer_revision':'b'*40,'local_path':str(path)}
            with self.assertRaises(ContractError): verified_local_snapshot(spec)

    def run_one(self, tmp, backend, **kwargs):
        inputs, _ = make_records([runtime()])
        runner = Runner(backend, Path(tmp), policies(), scorers(), head_hashes={s:str(s) for s in [17,29,43]}, **kwargs)
        return runner, runner.run(inputs)

    def test_t03_t06_memo_failure_shares_exact_c_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBackend(bad_memo=True); runner, output = self.run_one(tmp, b)
            self.assertEqual(len([x for x in b.calls if x[0] == 'M']), 3)
            c, d, f = output['C'][0], output['D'][0], output['F-17'][0]
            self.assertEqual(c['solver_cache_key'], d['solver_cache_key'])
            self.assertEqual(d['audit_status'], 'ERROR'); self.assertTrue(f['degraded'])
            self.assertEqual(f['final_label'], 'F')
            before = len(b.calls); again = runner.run(make_records([runtime()])[0])
            self.assertEqual(len(b.calls), before)
            self.assertEqual(again, output)

    def test_t05_t06_guard_shared_and_memo_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = FakeBackend(); _, o = self.run_one(tmp, b)
            self.assertEqual(len([x for x in b.calls if x[0] == 'G']), 1)
            self.assertEqual(o['C'][0]['solver_cache_key'], o['E-17'][0]['solver_cache_key'])
            self.assertEqual(o['D'][0]['solver_cache_key'], o['F-43'][0]['solver_cache_key'])
            self.assertNotEqual(o['C'][0]['solver_cache_key'], o['D'][0]['solver_cache_key'])
            self.assertEqual(o['E-17'][0]['guard_cache_key'], o['F-17'][0]['guard_cache_key'])
            self.assertEqual(len(o), 10)

    def test_t08_t17_failure_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, o = self.run_one(tmp, FakeBackend(guard_failure=True))
            self.assertTrue(o['F-17'][0]['degraded']); self.assertEqual(o['F-17'][0]['final_label'], 'A')
        with tempfile.TemporaryDirectory() as tmp:
            _, o = self.run_one(tmp, FakeBackend(bad_m=True))
            self.assertEqual(o['F-17'][0]['status'], 'ERROR'); self.assertIsNone(o['F-17'][0]['final_label'])
        with tempfile.TemporaryDirectory() as tmp:
            _, o = self.run_one(tmp, FakeBackend(memo_extra=10000))
            self.assertEqual(o['D'][0]['solver_cache_key'], o['C'][0]['solver_cache_key'])
            self.assertIn('R_MEMO_M_CAP', o['D'][0]['failure_codes'])
        with tempfile.TemporaryDirectory() as tmp:
            _, o = self.run_one(tmp, FakeBackend(), caps={'R':1, 'M':1, 'G':1})
            self.assertEqual(o['C'][0]['status'], 'ERROR')

    def test_resume_rejects_changed_inputs_or_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner, _ = self.run_one(tmp, FakeBackend())
            x = runtime(); x['question'] += ' changed'
            with self.assertRaises(ContractError): runner.run(make_records([x])[0])

    def test_terminal_last_position_and_gpu_limit(self):
        self.assertEqual(terminal_completion([9,8,1], {1,106}, 3), ([9,8,1], 'stop'))
        self.assertEqual(terminal_completion([9,8,7], {1,106}, 3)[1], 'length')
        self.assertEqual(terminal_completion([9,106,0,0], {1,106}, 4)[0], [9,106])
        self.assertEqual(select_gpu('0,1', apply=False), '0,1')
        self.assertEqual(select_gpu('0,1,2,3',apply=False),'0,1,2,3')
        for value in ['0,1,2,3,4','0,0','auto','-1','cuda:0']:
            with self.assertRaises(ContractError): select_gpu(value, apply=False)


if __name__ == '__main__': unittest.main()
