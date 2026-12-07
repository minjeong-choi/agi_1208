import tempfile
import unittest
from pathlib import Path

from gemma_abstention.contracts import ContractError
from gemma_abstention.data import make_records
from gemma_abstention.locks import create_decision_lock, seal_predictions, score_sealed, verify_lock
from gemma_abstention.runner import Runner
from gemma_abstention.storage import read_json, read_jsonl, write_json, write_jsonl
from test_contracts import runtime
from test_runner import FakeBackend, policies, scorers


class PipelineTests(unittest.TestCase):
    def test_swapped_guard_results_between_rows_are_rejected(self):
        from gemma_abstention.workflows import synthetic_demo
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); synthetic_demo(root,iterations=10)
            for run in ['E-17','F-17']:
                path=root/'run'/(run+'.jsonl'); rows=read_jsonl(path)
                a=next(r for r in rows if r['guard_score']==.1); b=next(r for r in rows if r['guard_score']==.9)
                for key in ['guard_score','guard_cache_key','final_label','guard_overrode']:
                    a[key],b[key]=b[key],a[key]
                write_jsonl(path,rows)
            with self.assertRaises(ContractError): seal_predictions(root/'decision_lock.json',root/'run',root/'bad_seal.json')

    def test_arbitrary_uniform_config_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,lock=self.setup_run(tmp)
            for path in (root/'run').glob('*.jsonl'):
                if path.name=='attempts.jsonl': continue
                rows=read_jsonl(path)
                for row in rows: row['config_hash']='fake'
                write_jsonl(path,rows)
            with self.assertRaises(ContractError): seal_predictions(lock,root/'run',root/'seal.json')

    def test_missing_guard_key_or_raw_completion_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,lock=self.setup_run(tmp)
            p=root/'run/E-17.jsonl'; rows=read_jsonl(p)
            rows[0].update(guard_cache_key=None,guard_score=.2,final_label='A',guard_overrode=False)
            write_jsonl(p,rows)
            with self.assertRaises(ContractError): seal_predictions(lock,root/'run',root/'seal.json')
        with tempfile.TemporaryDirectory() as tmp:
            root,lock=self.setup_run(tmp)
            rows=read_jsonl(root/'run/A.jsonl')
            (root/'run/cache'/(rows[0]['solver_cache_key']+'.json')).unlink()
            with self.assertRaises(ContractError): seal_predictions(lock,root/'run',root/'seal.json')

    def setup_run(self, tmp):
        root = Path(tmp); inputs,_ = make_records([runtime()])
        write_jsonl(root/'inputs.jsonl',inputs)
        write_json(root/'policies.json', {k:{'policy':v.as_dict()} for k,v in policies().items()})
        gold = [{'sample_id':inputs[0]['sample_id'],'gold':'F'}]
        write_jsonl(root/'gold.jsonl',gold)
        lock = root/'decision.json'
        create_decision_lock(lock, {'inputs':root/'inputs.jsonl','policies':root/'policies.json'}, 'synthetic')
        runner = Runner(FakeBackend(),root/'run',policies(),scorers(),head_hashes={s:str(s) for s in [17,29,43]})
        runner.run(inputs)
        return root,lock

    def test_t18_all_predictions_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,lock = self.setup_run(tmp)
            (root/'run/F-43.jsonl').unlink()
            with self.assertRaises(ContractError): seal_predictions(lock,root/'run',root/'seal.json')
            with self.assertRaises((ContractError,FileNotFoundError)):
                score_sealed(root/'seal.json',root/'gold.jsonl',root/'report',iterations=10)

    def test_full_seal_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,lock = self.setup_run(tmp)
            seal_predictions(lock,root/'run',root/'seal.json')
            metrics = score_sealed(root/'seal.json',root/'gold.jsonl',root/'report',iterations=10)
            self.assertEqual(len(metrics['runs']),10)
            self.assertEqual(metrics['experiment_kind'],'synthetic')
            self.assertEqual(metrics['runs']['F-17']['final']['unknown_recall']['value'],1.)
            with (root/'run/A.jsonl').open('a') as f: f.write('\n')
            with self.assertRaises(ContractError): score_sealed(root/'seal.json',root/'gold.jsonl',root/'report2',iterations=10)

    def test_configuration_tamper_and_fake_primary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,lock = self.setup_run(tmp)
            with self.assertRaises(ContractError): verify_lock(lock,expected_kind='primary')
            write_json(root/'policies.json',{})
            with self.assertRaises(ContractError): verify_lock(lock)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ContractError): create_decision_lock(Path(tmp)/'x.json',{},'primary')

    def test_controller_and_shared_native_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,lock = self.setup_run(tmp)
            p=root/'run/E-17.jsonl'; rows=read_jsonl(p); rows[0]['native_label']='B'; write_jsonl(p,rows)
            with self.assertRaises(ContractError): seal_predictions(lock,root/'run',root/'seal.json')


if __name__ == '__main__': unittest.main()
