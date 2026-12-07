"""Prepare development-only inputs; never rename exposed data as a new holdout."""
import hashlib
import json
import os
from collections import Counter,defaultdict
from pathlib import Path

from gemma_abstention.prompts import prompt_lock
from .core import PLANNER_TEMPLATE,VERSION
from .runner import atomic_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/input_planning_v1'
STORAGE_DIR=Path(os.environ.get('INPUT_PLANNING_STORAGE_DIR',str(ROOT/'runs/input_planning_v1')))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()

def rows(path):
    with Path(path).open() as f:return [json.loads(s) for s in f if s.strip()]

def write_rows(path,records):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n')

def main():
    OUT.mkdir(exist_ok=True)
    inputs=rows(ROOT/'artifacts/source/inputs.jsonl');labels=rows(ROOT/'artifacts/source/labels.jsonl')
    by={r['sample_id']:r for r in inputs};assert len(by)==592
    buckets=defaultdict(list)
    for r in labels:buckets[(r['domain'],'AD' if r['gold'] in 'ABCD' else r['gold'])].append(r['sample_id'])
    chosen=[]
    for key,ids in sorted(buckets.items()):
        ids.sort(key=lambda s:hashlib.sha256(('20261207-smoke:'+s).encode()).hexdigest())
        chosen.extend(ids[:2])
    for r in sorted(inputs,key=lambda r:len(r['question']),reverse=True):
        if r['sample_id'] not in chosen:chosen.append(r['sample_id'])
        if len(chosen)>=18:break
    dev=OUT/'development';dev.mkdir(exist_ok=True)
    write_rows(dev/'inputs.jsonl',inputs)
    write_rows(dev/'labels.jsonl',[r|{'original_split':r['split'],'split':'exposed_development'} for r in labels])
    write_rows(dev/'smoke_inputs.jsonl',[by[s] for s in chosen])
    write_rows(dev/'smoke_labels.jsonl',[r for r in labels if r['sample_id'] in set(chosen)])
    config=json.loads((ROOT/'configs/experiment.actual.json').read_text())
    config.update(experiment_id='input_planning_v1',candidate='P0',max_gpus=4,
                  s_cap=4096,m_cap=8192,s_budget=512,m_budget=16,s_timeout_s=120,m_timeout_s=60,
                  semantic_retries=0,source_only=True,raw_root=str(STORAGE_DIR/'runs'),
                  experiment_storage_root=str(STORAGE_DIR),cache_dir=str(STORAGE_DIR/'cache'),
                  generation_batch_size=1,readiness={'overall_applied':.95,'domain_applied':.90,'F_applied':.90},
                  code_version=VERSION,prompt_hashes=prompt_lock(),planner_template=PLANNER_TEMPLATE,
                  no_human_review_completed=True)
    cache_root=os.environ.get('MODEL_CACHE_ROOT')
    for spec in config['models'].values():
        assert Path(spec['local_path']).exists()
        if cache_root:
            allowed=Path(cache_root).resolve()
            assert Path(spec['local_path']).resolve().is_relative_to(allowed)
            for p in Path(spec['local_path']).glob('*.safetensors'):
                assert p.resolve().is_relative_to(allowed)
    atomic_json(OUT/'config.json',config)
    manifest={'status':'DEVELOPMENT_ONLY','rows':592,'families':len({r['family_id'] for r in labels}),
              'unknown':sum(r['gold']=='F' for r in labels),'smoke_rows':len(chosen),
              'exposure':'All rows previously used in this project; not independent selection or audit.',
              'new_target_access':False,'human_review_status':'PENDING',
              'label_counts':dict(Counter(r['gold'] for r in labels)),
              'files':{str(p):sha(p) for p in sorted(dev.glob('*.jsonl'))},
              'source_spec_sha256':sha(ROOT/'prompt/Gemma3_질문별_입력_계획기_설계.md')}
    atomic_json(OUT/'development_manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'},ensure_ascii=False))

if __name__=='__main__':main()
