"""A single GPU, input-only worker. No evaluation label loading."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from gemma_abstention.backend import select_gpu
from gemma_abstention.contracts import content_hash
from gemma_abstention.prompts import prompt_lock
from .runner import CallStore,atomic_json,evaluate_pair
from .prepare import OUT,ROOT,STORAGE_DIR,sha

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True);ap.add_argument('--run',required=True);ap.add_argument('--gpu',required=True)
    ap.add_argument('--candidate',default='P0',choices=['P0','P1_SCHEMA','P2_STRUCTURED'])
    ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--small-smoke',action='store_true')
    args=ap.parse_args()
    assert re.fullmatch(r'[a-zA-Z0-9_-]+',args.run),'invalid run identifier'
    assert 1<=args.shards<=4 and 0<=args.shard<args.shards
    select_gpu(args.gpu)
    source=Path(args.input).resolve()
    assert source.is_relative_to((OUT/'development').resolve()),'only registered development inputs are permitted'
    manifest=json.loads((OUT/'development_manifest.json').read_text())
    assert str(source) in manifest['files'] and sha(source)==manifest['files'][str(source)],'unregistered/changed inputs'
    records=[json.loads(s) for s in source.read_text().splitlines() if s]
    if args.small_smoke:
        assert len(records)<=18,'bounded source smoke only'
        folder=OUT/'small_smoke'/args.run
    else:
        folder=STORAGE_DIR/'runs'/args.run
        assert folder.resolve().is_relative_to(STORAGE_DIR.resolve())
    folder.mkdir(parents=True,exist_ok=True)
    # A real write is required; no automatic home/tmp fallback for production logs.
    probe=folder/('.write_probe_'+str(args.shard));probe.write_text('probe');probe.unlink()
    config=json.loads((OUT/'config.json').read_text());config['candidate']=args.candidate
    assert config['prompt_hashes']==prompt_lock(),'historical M prompts changed'
    assert config['dtype']=='float32' and config['attention_backend']=='eager'
    assert config['source_only'] and config['max_gpus']<=4
    os.environ['HF_HOME']=str(STORAGE_DIR/'cache');os.environ['HF_HUB_CACHE']=str(STORAGE_DIR/'cache')
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(STORAGE_DIR/'cache'/'torchinductor')
    os.environ['TRITON_CACHE_DIR']=str(STORAGE_DIR/'cache'/'triton')
    os.environ['CUDA_CACHE_DISABLE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
    os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
    from .runtime import FrozenRuntime
    print(json.dumps({'event':'LOAD','gpu':args.gpu,'candidate':args.candidate,'rows':len(records)},ensure_ascii=False),flush=True)
    backend=FrozenRuntime(config)
    engine=[ROOT/'gemma_input_planning'/name for name in ['core.py','runner.py','runtime.py','worker.py','structured.py']]
    contract={'config':config,'observed':backend.observed,'code':{p.name:sha(p) for p in engine},
              'input_sha256':sha(source),'gpu_count_cap':4,'source_only':True}
    contract_hash=content_hash(contract)
    sub=folder/f'worker_{args.shard}';sub.mkdir(exist_ok=True)
    if (sub/'lock.json').exists():
        assert json.loads((sub/'lock.json').read_text())==contract,'resume contract differs; use a new run ID'
    else:atomic_json(sub/'lock.json',contract)
    snapshot=sub/'engine_snapshot';snapshot.mkdir(exist_ok=True)
    for path in engine:
        dest=snapshot/path.name
        if dest.exists():assert sha(dest)==contract['code'][path.name],'code snapshot mismatch'
        else:
            dest.write_bytes(path.read_bytes())
            assert sha(dest)==contract['code'][path.name]
    atomic_json(sub/f'environment_{time.time_ns()}.json',backend.environment)
    store=CallStore(sub/'calls',contract_hash);pred=sub/'predictions.jsonl'
    existing={}
    if pred.exists():
        for line in pred.read_text().splitlines():
            r=json.loads(line);key=(r['sample_id'],r['condition'])
            if key in existing:raise ValueError('duplicate committed prediction')
            existing[key]=r
    selected=records[args.shard::args.shards];start=time.perf_counter()
    for i,record in enumerate(selected):
        sid=record['sample_id']
        if all((sid,c) in existing for c in 'CD'):continue
        pair=evaluate_pair(record,backend,store,config)
        with pred.open('a') as f:
            for r in pair:
                if (sid,r['condition']) in existing:continue
                r.update(run_id=args.run,candidate=args.candidate,contract_hash=contract_hash,physical_gpu=args.gpu,
                         exposure='exposed_development',cost_scope='paired_cached_evaluation_not_deployment_latency')
                f.write(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n');existing[(sid,r['condition'])]=r
            f.flush();os.fsync(f.fileno())
        d=pair[1]
        print(json.dumps({'event':'ITEM','done':i+1,'total':len(selected),'plan_applied':d['plan_applied'],
                          'failure':d['failure_reason'],'C':pair[0]['final_label'],'D':d['final_label'],
                          'S_tokens':d['s_output_tokens']},ensure_ascii=False),flush=True)
        if args.small_smoke:
            assert sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())<3*1024*1024,'small-smoke log bound exceeded'
    backend.close()
    seal={'status':'COMPLETE','rows':len(selected),'wall_seconds':time.perf_counter()-start,
          'physical_call_count_this_process':len(store.actual_ids),'prediction_sha256':sha(pred),
          'contract_hash':contract_hash,'source_only':True,'new_weights':False,'raw_storage':str(folder.resolve())}
    atomic_json(sub/'seal.json',seal)
    print(json.dumps(seal,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
