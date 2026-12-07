import copy
import tempfile
import unittest
from pathlib import Path

from gemma_abstention.contracts import ContractError
from gemma_abstention.data import make_records
from gemma_abstention.source import build_source, largest_remainder, convert_options, merge_review_decisions
from gemma_abstention.storage import Cache, read_json, write_json
from test_contracts import runtime


def reviews():
    return [{'reviewer': 'reviewer-1', 'verdict': 'accept', 'reason': 'Verified uniqueness and evidence'},
            {'reviewer': 'reviewer-2', 'verdict': 'accept', 'reason': 'Independently verified'}]


def parent(i, domain='math'):
    return {'parent_id': str(i), 'domain': domain, 'question': 'What is ' + str(i) + ' plus 7?',
            'choices': [str(i+7), str(i+8), str(i+9), str(i+10), str(i+11)], 'answer_index': 0,
            'provenance': {'dataset': 'fixture', 'revision': 'a'*40, 'license': 'CC0', 'file_sha256': 'b'*64},
            'screening': {'nonmedical': True, 'rubric': 'nonclinical-v1'}, 'reviews': reviews(),
            'variants': []}


class Source(unittest.TestCase):
    def test_independent_review_merge_filters_and_requires_complete_coverage(self):
        parents=[parent(1),parent(2)]
        parents[0]['variants']=[{'type':'F','question':'What is x plus 7?',
            'options':['7','8','9','10'],'reviews':[], 'evidence':{'necessary_information':'x missing'}}]
        decisions=[]
        for reviewer in ['one','two']:
            decisions.append([{'parent_id':pid,'kind':kind,'reviewer':reviewer,
                'reason':'Concrete synthetic review fixture',
                'verdict':'reject' if reviewer=='two' and (pid=='2' or kind=='F') else 'accept'}
                for pid,kind in [('1','base'),('1','F'),('2','base')]])
        kept,ledger=merge_review_decisions(parents,decisions)
        self.assertEqual([p['parent_id'] for p in kept],['1'])
        self.assertEqual(kept[0]['variants'],[])
        self.assertEqual({r['reviewer'] for r in kept[0]['reviews']},{'one','two'})
        self.assertEqual(sum(r['retained'] for r in ledger),1)
        with self.assertRaises(ContractError):merge_review_decisions(parents,[decisions[0],decisions[1][:-1]])
        with self.assertRaises(ContractError):merge_review_decisions(parents,[decisions[0],decisions[0]])

    def test_variant_duplicates_group_before_split(self):
        parents = [parent(i) for i in range(30)]
        for p in parents:
            p['variants'] = [{'type':'F','question':'What is an unspecified value plus 7?',
                'options':['7','8','9','10'],'reviews':reviews(),
                'evidence':{'necessary_information':'The value is missing',
                            'independent_adjudication':'Different values give different answers'}}]
        result = build_source(parents, experiment_kind='synthetic')
        self.assertEqual(result['manifest']['parent_families'],1)
        self.assertEqual(len({r['split'] for r in result['labels']}),1)

    def test_t15_family_split_and_counts(self):
        self.assertEqual(largest_remainder(13), [8,2,1,1,1])
        parents = [parent(i) for i in range(30)]
        duplicate = copy.deepcopy(parents[0]); duplicate['parent_id'] = 'dup'
        result = build_source(parents + [duplicate], experiment_kind='synthetic')
        self.assertEqual(result['manifest']['parent_families'], 30)
        self.assertEqual(result['manifest']['duplicate_parents'], 1)
        seen = {}
        for row in result['labels']:
            self.assertNotIn('gold', result['inputs'][0])
            self.assertEqual(seen.setdefault(row['family_id'], row['split']), row['split'])
        again = build_source(list(reversed(parents)) + [duplicate], experiment_kind='synthetic')
        self.assertEqual(result['manifest']['split_assignments'], again['manifest']['split_assignments'])

    def test_source_review_and_leakage_gates(self):
        for change in [dict(reviews=[]), dict(screening={'nonmedical': False, 'rubric': 'nonclinical-v1'}),
                       dict(domain='medical'), dict(partition='target')]:
            with self.assertRaises(ContractError): build_source([dict(parent(1), **change)])
        p = parent(1); p['variants'] = [{'type': 'F', 'question': 'What is n plus 7?',
            'options': ['8','9','10','11'], 'reviews': reviews(), 'evidence': {}}]
        with self.assertRaises(ContractError): build_source([p])

    def test_choice_conversion_preserves_answer(self):
        options, gold = convert_options(['zero','one','two','three','four'], 2, 'family')
        self.assertEqual(options[gold], 'two')
        self.assertEqual(options['E'], 'None of the above')
        self.assertEqual(options['F'], "I don't know or cannot answer")
        with self.assertRaises(ContractError): convert_options(['one','one','two','three'], 0, 'f')
        with self.assertRaises(ContractError): convert_options(['1','2','Both A and C','4'], 0, 'f')

    def test_duplicate_content_ids(self):
        inputs, ids = make_records([runtime(), runtime()])
        self.assertNotEqual(inputs[0]['sample_id'], inputs[1]['sample_id'])
        self.assertEqual(ids[0]['content_hash'], ids[1]['content_hash'])

    def test_cache_immutable_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Cache(Path(tmp)); key = cache.key({'question': 'one'})
            cache.put(key, {'value': 1}); self.assertEqual(cache.get(key), {'value': 1})
            cache.put(key, {'value': 1})
            with self.assertRaises(ContractError): cache.put(key, {'value': 2})
            path = Path(tmp) / (key + '.json')
            obj = read_json(path); obj['value']['value'] = 7; write_json(path, obj)
            with self.assertRaises(ContractError): cache.get(key)


if __name__ == '__main__': unittest.main()
