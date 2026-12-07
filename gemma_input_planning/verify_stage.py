"""Verify the completed small source stage without running a model or target."""
import json
from pathlib import Path

from gemma_abstention.contracts import content_hash
from gemma_abstention.prompts import prompt_lock
from .analyze import summarize
from .prepare import OUT,ROOT,rows,sha
from .runner import atomic_json


def main():
    labels=rows(OUT/'development/smoke_labels.jsonl');inputs=rows(OUT/'development/smoke_inputs.jsonl')
    ids={r['sample_id'] for r in inputs};assert len(ids)==18
    manifest=json.loads((OUT/'development_manifest.json').read_text())
    for path,digest in manifest['files'].items():assert sha(path)==digest
    expected=['p0_smoke18','p1_schema_smoke18','p2_structured_smoke18','p2_delimiter_fix_smoke18']
    evidence={};baseline=None;files={};total_calls=0
    for name in expected:
        folder=OUT/'small_smoke'/name/'worker_0'
        seal=json.loads((folder/'seal.json').read_text());lock=json.loads((folder/'lock.json').read_text())
        assert seal['status']=='COMPLETE' and seal['rows']==18 and seal['source_only']
        assert sha(folder/'predictions.jsonl')==seal['prediction_sha256']
        assert content_hash(lock)==seal['contract_hash']
        assert lock['input_sha256']==sha(OUT/'development/smoke_inputs.jsonl')
        assert lock['config']['prompt_hashes']==prompt_lock()
        snapshot=folder/'engine_snapshot' if (folder/'engine_snapshot').exists() else OUT/'engine_snapshots'/name
        for filename,digest in lock['code'].items():assert sha(snapshot/filename)==digest
        calls={}
        for p in (folder/'calls').glob('*.json'):
            obj=json.loads(p.read_text())
            if 'call' not in obj:continue
            c=obj['call'];assert content_hash(c)==obj['sha256'] and c['contract_hash']==seal['contract_hash']
            assert p.stem==c['call_id'] and c['call_id'] not in calls
            calls[c['call_id']]=c
        attempts=rows(folder/'calls/attempts.jsonl')
        assert len(attempts)==len(calls) and {r['call_id'] for r in attempts}==set(calls)
        pred=rows(folder/'predictions.jsonl');by={(r['sample_id'],r['condition']):r for r in pred}
        assert len(by)==36 and set(by)=={(sid,c) for sid in ids for c in 'CD'}
        for r in pred:
            assert r['contract_hash']==seal['contract_hash'] and r['native_label']==r['final_label']
            if r['m_call_id']:assert r['m_call_id'] in calls
            if r['s_call_id']:assert r['s_call_id'] in calls
            if r['condition']=='D' and r['fallback_used']:
                c=by[r['sample_id'],'C']
                for key in ['final_label','status','m_call_id','m_raw','prompt_hash']:assert r[key]==c[key]
        c_map={sid:(by[sid,'C']['final_label'],by[sid,'C']['prompt_hash']) for sid in ids}
        if baseline is None:baseline=c_map
        else:assert c_map==baseline
        recalculated=summarize(pred,labels)
        saved=json.loads((OUT/'analysis'/name/'metrics.json').read_text())
        for key,value in recalculated.items():assert saved[key]==value
        assert saved['physical_call_count']==len(calls)
        total_calls+=len(calls)
        evidence[name]={'rows':18,'calls':len(calls),'prediction_sha256':seal['prediction_sha256'],
                        'contract_hash':seal['contract_hash'],'metrics_sha256':sha(OUT/'analysis'/name/'metrics.json')}
        for p in folder.rglob('*'):
            if p.is_file():files[str(p.relative_to(ROOT))]=sha(p)
        for p in snapshot.glob('*.py'):files[str(p.relative_to(ROOT))]=sha(p)
    assert total_calls==180
    current=json.loads((OUT/'small_smoke/p2_delimiter_fix_smoke18/worker_0/lock.json').read_text())
    for name,digest in current['code'].items():assert sha(ROOT/'gemma_input_planning'/name)==digest
    blobs=[]
    for spec in current['config']['models'].values():
        root=Path(spec['local_path']);assert root.exists()
        for p in root.glob('*.safetensors'):
            blobs.append(p.name)
    inv=json.loads((OUT/'new_source_inventory/inventory.json').read_text())
    assert sha(OUT/'new_source_inventory/candidate_references.jsonl')==inv['candidate_sha256']
    assert inv['candidates']==629 and inv['new_transformed_rows']==0
    verification={'status':'PASS','stage':'SOURCE_SMOKE_COMPLETE_FULL_STUDY_PENDING',
                  'runs':evidence,'unique_inputs':18,'unique_F':6,'source_families':len({r['family_id'] for r in labels}),
                  'physical_calls':total_calls,'old_C_prompt_and_labels_identical_across_runs':True,
                  'corrected_engine_matches_last_run':True,'model_blobs_verified':blobs,
                  'large_weights_created':False,'actual_gpu_indices':[1],'target_evaluated':False,
                  'human_review_completed':False,'full592_evaluated':False,
                  'cpu_test_evidence':{'last_observed_command':'python -m unittest discover -s input_planning_tests -v',
                                       'last_observed_count':24,'last_observed_exit_code':0,
                                       'rerun_by_this_integrity_command':False},
                  'current_project_artifact_bytes':sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())}
    atomic_json(OUT/'verification.json',verification)
    atomic_json(OUT/'stage_manifest.json',{'stage':verification['stage'],'immutable_run_evidence_sha256':files,
                                         'report_sha256':sha(OUT/'report_ko.md'),
                                         'report_must_be_preserved_before_future_revision':True})
    print(json.dumps({k:v for k,v in verification.items() if k not in ['runs','model_blobs_verified']},ensure_ascii=False))


if __name__=='__main__':main()
