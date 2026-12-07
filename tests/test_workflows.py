import tempfile
import unittest
from pathlib import Path

from gemma_abstention.contracts import ContractError
from gemma_abstention.workflows import save_source, load_source, synthetic_demo, validate_policy_set, validate_native_rows, smoke_memo
from gemma_abstention.storage import read_jsonl, write_jsonl
from test_source import parent


class WorkflowTests(unittest.TestCase):
    def test_loader_smoke_checks_required_r_fallback_without_repair(self):
        from gemma_abstention.backend import Completion
        from gemma_abstention.prompts import solver_prompt
        from test_contracts import runtime
        result=smoke_memo(Completion('```json\n{}\n```','stop',1,3,.1,0),runtime())
        self.assertIsNone(result['memo']);self.assertEqual(result['status'],'INVALID_FALLBACK')
        self.assertEqual(solver_prompt(runtime(),'D',result['memo']),solver_prompt(runtime(),'C'))

    def test_source_audit_rejects_stale_policy_before_execution(self):
        from unittest.mock import patch
        from gemma_abstention.workflows import run_source
        from gemma_abstention.storage import write_json
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'policies.json'; write_json(path,{'E-17':{'source_manifest_hash':'source'}})
            bundle={'inputs':[],'labels':[],'manifest_hash':'source'}
            with patch('gemma_abstention.workflows.load_source',return_value=bundle), \
                 patch('gemma_abstention.workflows.load_scorers',return_value=({},{})), \
                 patch('gemma_abstention.workflows.Runner') as runner:
                with self.assertRaises(ContractError): run_source(tmp,{},'source_audit',tmp,'heads',path)
                runner.assert_not_called()

    def test_calibration_rejects_swapped_c_d_files(self):
        from gemma_abstention.runner import Runner,default_plan
        from gemma_abstention.data import make_records
        from gemma_abstention.storage import read_json,write_jsonl
        from test_runner import FakeBackend
        from test_contracts import runtime
        with tempfile.TemporaryDirectory() as tmp:
            inputs,_=make_records([runtime()]); Runner(FakeBackend(),tmp,plan=default_plan()[:4]).run(inputs)
            manifest=read_json(Path(tmp)/'run_manifest.json')
            validate_native_rows(tmp,'C',inputs,manifest)
            write_jsonl(Path(tmp)/'C.jsonl',read_jsonl(Path(tmp)/'D.jsonl'))
            with self.assertRaises(ContractError): validate_native_rows(tmp,'C',inputs,manifest)

    def test_source_bundle_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_source([parent(i) for i in range(20)],Path(tmp),experiment_kind='synthetic')
            with self.assertRaises(ContractError): load_source(tmp)
            bundle=load_source(tmp,expected_kind='synthetic')
            self.assertEqual(len(bundle['inputs']),20)
            rows=read_jsonl(Path(tmp)/'labels.jsonl'); rows[0]['gold']='F'; write_jsonl(Path(tmp)/'labels.jsonl',rows)
            with self.assertRaises(ContractError): load_source(tmp,expected_kind='synthetic')

    def test_demo_is_complete_and_explicitly_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=synthetic_demo(Path(tmp),iterations=10)
            self.assertEqual(r['experiment_kind'],'synthetic')
            self.assertEqual(len(r['runs']),10)
            self.assertTrue((Path(tmp)/'report/metrics.json').exists())


if __name__ == '__main__': unittest.main()
