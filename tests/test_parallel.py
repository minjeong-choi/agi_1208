import tempfile
import unittest
from pathlib import Path

from gemma_abstention.contracts import ContractError
from gemma_abstention.data import make_records
from gemma_abstention.parallel import partition_inputs, merge_runs
from gemma_abstention.runner import Runner
from gemma_abstention.locks import create_decision_lock, seal_predictions
from gemma_abstention.storage import write_json,write_jsonl,read_jsonl
from test_contracts import runtime
from test_runner import FakeBackend,policies,scorers


class ParallelTests(unittest.TestCase):
    def test_duplicate_content_stays_in_one_partition(self):
        inputs,_=make_records([runtime(),runtime()])
        parts=partition_inputs(inputs,2)
        self.assertEqual(sorted(len(p) for p in parts),[0,2])
        self.assertEqual(sum(map(len,partition_inputs(inputs,4))),2)
        with self.assertRaises(ContractError): partition_inputs(inputs,5)

    def test_four_workers_merge_and_seal_without_changing_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            items=[]
            for i in range(40):
                r=runtime();r['question']+=' Item '+str(i);items.append(r)
            inputs,_=make_records(items);parts=partition_inputs(inputs,4)
            self.assertTrue(all(parts))
            paths=[]
            for i,part in enumerate(parts):
                path=root/f'worker{i}';paths.append(path)
                Runner(FakeBackend(),path,policies(),scorers(),{s:str(s) for s in [17,29,43]}).run(part)
            merged=merge_runs(inputs,paths,root/'merged')
            self.assertEqual(len(merged['F-17']),40)
            self.assertTrue(all(r['final_label']=='F' for r in merged['F-17']))
            write_jsonl(root/'inputs.jsonl',inputs)
            write_json(root/'policies.json',{k:{'policy':v.as_dict()} for k,v in policies().items()})
            create_decision_lock(root/'lock.json',{'inputs':root/'inputs.jsonl','policies':root/'policies.json'},'synthetic')
            seal_predictions(root/'lock.json',root/'merged',root/'seal.json')
            with self.assertRaises(ContractError): merge_runs(inputs,[paths[0],paths[0]],root/'bad')


if __name__=='__main__':unittest.main()
