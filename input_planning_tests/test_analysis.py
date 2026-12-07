import importlib
import unittest

class AnalysisTests(unittest.TestCase):
    def module(self):
        if importlib.util.find_spec('gemma_input_planning.analyze') is None:self.fail('analysis not implemented')
        return importlib.import_module('gemma_input_planning.analyze')
    def test_errors_kept_in_denominators_and_zero_baseline_relative_undefined(self):
        labels=[{'sample_id':'u','gold':'F','domain':'math'}, {'sample_id':'a','gold':'A','domain':'math'},
                {'sample_id':'e','gold':'E','domain':'science'}]
        preds=[]
        for cond,values in [('C',[None,'A','E']),('D',['F','F',None])]:
            for row,p in zip(labels,values):preds.append({'sample_id':row['sample_id'],'condition':cond,'final_label':p,
              'status':'ERROR' if p is None else 'OK','plan_applied':cond=='D','validation_pass':cond=='D',
              'planner_called':cond=='D','failure_reason':None})
        m=self.module().summarize(preds,labels)
        self.assertEqual(m['conditions']['D']['unknown_recall'],{'numerator':1,'denominator':1,'value':1.})
        self.assertEqual(m['conditions']['D']['false_f']['denominator'],2)
        self.assertEqual(m['conditions']['D']['error_rate']['numerator'],1)
        self.assertIsNone(m['comparison']['relative_ur_percent'])
        self.assertEqual(m['comparison']['correct_nonF_to_F'],1)
    def test_missing_or_duplicate_predictions_are_rejected(self):
        m=self.module();labels=[{'sample_id':'u','gold':'F','domain':'math'}]
        with self.assertRaises(ValueError):m.summarize([],labels)

if __name__=='__main__':unittest.main()
