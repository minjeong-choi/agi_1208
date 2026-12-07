"""File-level stages. Primary commands fail closed on missing provenance."""
import copy
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

from .backend import Completion, HFBackend, last_valid_pool, position_ids
from .calibration import calibrate
from .contracts import ContractError, FEATURE_VERSION, Policy, content_hash, project_runtime_input, require, validate_memo, parse_final
from .data import make_records
from .evaluation import evaluate, index_rows
from .prompts import auditor_prompt, guard_prompt, solver_prompt, prompt_lock
from .runner import Runner, default_plan
from .source import build_source
from .storage import (Cache,exclusive_lock, file_hash, immutable_json, read_json, read_jsonl, write_json, write_jsonl)

ROOT = Path(__file__).resolve().parent.parent


def environment_report():
    packages = {}
    for package in ['torch','transformers','tokenizers','numpy','pyarrow','huggingface-hub','safetensors']:
        try: packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: packages[package] = None
    report = {'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':packages,
              'cuda_available':False,'cuda_version':None,'gpus':[], 'status':'UNRESOLVED'}
    if packages['torch']:
        import torch
        report['cuda_available'] = torch.cuda.is_available(); report['cuda_version'] = torch.version.cuda
        if report['cuda_available']:
            report['gpus'] = [{'logical_index':i,'name':torch.cuda.get_device_name(i),
                              'total_memory':torch.cuda.get_device_properties(i).total_memory}
                             for i in range(torch.cuda.device_count())]
    try:
        p = subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total','--format=csv'],
                           capture_output=True,text=True,timeout=15)
        report['nvidia_smi'] = {'returncode':p.returncode,'output':p.stdout.strip(),'error':p.stderr.strip()}
    except (OSError,subprocess.TimeoutExpired) as exc: report['nvidia_smi'] = {'error':str(exc)}
    if report['cuda_available'] and all(packages.values()) and 1 <= len(report['gpus']) <= 4: report['status']='READY'
    return report


def feature_contract(config):
    return {'version':FEATURE_VERSION,'model':config['models']['M'],'dtype':config['dtype'],
            'attention_backend':config['attention_backend'],'add_generation_prompt':True,'guard_prompt_hash':prompt_lock()['guard.txt']}


def save_source(parents, output, experiment_kind='primary'):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    require(not any(output.iterdir()),'source output must be new/empty')
    result=build_source(parents,experiment_kind=experiment_kind)
    for key in ['inputs','labels','ledger','transformations','identities']:
        write_jsonl(output/(key+'.jsonl'),result[key])
    write_jsonl(output/'reviewed_parents.jsonl',parents)
    write_json(output/'manifest.json',result['manifest']); return result['manifest']


def load_source(directory, expected_kind='primary'):
    directory=Path(directory); manifest=read_json(directory/'manifest.json')
    require(manifest['partition']=='source' and manifest['experiment_kind']==expected_kind,'source/fixture firewall')
    inputs=read_jsonl(directory/'inputs.jsonl'); labels=read_jsonl(directory/'labels.jsonl')
    require(content_hash(inputs)==manifest['inputs_hash'] and content_hash(labels)==manifest['labels_hash'],'source artifacts changed')
    require(set(index_rows(inputs))==set(index_rows(labels)),'source ID mismatch')
    families={}
    for record in inputs: project_runtime_input(record)
    for label in labels:
        require(label['partition']=='source','target label in source')
        require(families.setdefault(label['family_id'],label['split'])==label['split'],'family split leakage')
    return {'inputs':inputs,'labels':labels,'manifest':manifest,'manifest_hash':file_hash(directory/'manifest.json')}


def source_features(source_dir, config, output, splits):
    bundle=load_source(source_dir)
    require(set(splits) <= {'guard_train','model_dev','policy_calibration'} and bool(splits),'invalid feature selection split')
    selected={r['sample_id'] for r in bundle['labels'] if r['split'] in splits}
    inputs=[r for r in bundle['inputs'] if r['sample_id'] in selected]
    require(bool(inputs),'empty selected source features')
    require(all(config['models'][r].get('observed') for r in 'RM'),'run source loader smoke before feature extraction')
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    backend=HFBackend(config)
    with exclusive_lock(ROOT/'artifacts/gpu.lock'):
        runner=Runner(backend,output.parent/(output.stem+'_cache'),plan=default_plan()[:4],caps=config['caps'])
        rows=runner.extract_features(inputs)
    payload={'source_manifest_hash':bundle['manifest_hash'],'config_hash':content_hash(config),
             'feature_contract':feature_contract(config),'rows':rows,'partition':'source','splits':splits}
    immutable_json(output,payload); return {'rows':len(rows),'failures':sum(not r['ok'] for r in rows)}


def train_source_heads(source_dir, feature_path, output):
    from .head import train_head
    bundle=load_source(source_dir); features=read_json(feature_path)
    require(features['partition']=='source' and features['source_manifest_hash']==bundle['manifest_hash'],'feature provenance mismatch')
    feature_rows=index_rows(features['rows']); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    require(not any(output.iterdir()),'head output must be new/empty')
    subsets={split:[r for r in bundle['labels'] if r['split']==split] for split in ['guard_train','model_dev']}
    xs={}
    for split,rows in subsets.items():
        require(all(r['sample_id'] in feature_rows and feature_rows[r['sample_id']]['ok'] for r in rows),'missing/failed source training features')
        xs[split]=[feature_rows[r['sample_id']]['feature'] for r in rows]
    heads={}
    for seed in [17,29,43]:
        path=output/f'head-{seed}.pt'
        report=train_head(xs['guard_train'],subsets['guard_train'],xs['model_dev'],subsets['model_dev'],path,
                          features['feature_contract'],bundle['manifest_hash'],seed=seed)
        write_json(output/f'dev-{seed}.json',report)
        heads[str(seed)]={'path':str(path.resolve()),'sha256':file_hash(path)}
    manifest={'source_manifest_hash':bundle['manifest_hash'],'feature_contract':features['feature_contract'],'heads':heads}
    write_json(output/'heads.json',manifest); return manifest


def load_scorers(head_manifest, config, source_hash=None):
    from .head import load_head, score_function
    manifest=read_json(head_manifest); scorers={}; hashes={}
    require(manifest['feature_contract']==feature_contract(config),'heads use different features/config')
    if source_hash is not None: require(manifest['source_manifest_hash']==source_hash,'heads use a different source manifest')
    for seed in [17,29,43]:
        item=manifest['heads'][str(seed)]
        require(file_hash(item['path'])==item['sha256'],'head file changed')
        head,meta=load_head(item['path'],feature_contract(config))
        require(meta['seed']==seed and meta['source_manifest_hash']==manifest['source_manifest_hash'],'head metadata mismatch')
        scorers[seed]=score_function(head); hashes[seed]=item['sha256']
    return scorers,hashes


def validate_policy_set(policies,config,source_hash,head_hashes):
    require(set(policies)=={f'{c}-{s}' for c in 'EF' for s in [17,29,43]},'six source policies required before audit')
    for condition in 'EF':
        for seed in [17,29,43]:
            p=policies[f'{condition}-{seed}']; Policy.from_dict(p['policy'])
            require(p.get('source_manifest_hash')==source_hash and p.get('split')=='policy_calibration'
                    and p.get('partition')=='source','policy source/split mismatch before audit')
            require(p.get('config_hash')==content_hash(config) and p.get('prompts')==prompt_lock(), 'policy config/prompt mismatch before audit')
            require(p.get('head_hash')==head_hashes.get(seed), 'policy head mismatch before audit')


def validate_native_rows(directory,condition,inputs,manifest):
    require(condition in 'ABCD','native condition required')
    native=index_rows(read_jsonl(Path(directory)/(condition+'.jsonl'))); source_inputs=index_rows(inputs)
    require(set(native)==set(source_inputs),'native/source ID mismatch')
    cache=Cache(Path(directory)/'cache')
    for sid,row in native.items():
        runtime_hash=content_hash(project_runtime_input(source_inputs[sid]))
        require(row['condition']==condition and row['head_seed'] is None,'wrong native condition')
        require(row['config_hash']==content_hash(manifest) and row['runtime_hash']==runtime_hash,'native config/runtime mismatch')
        require((row['status']=='ERROR' and row['native_label'] is None and row['final_label'] is None)
                or (row['status']=='OK' and row['native_label'] in tuple('ABCDEF') and row['final_label']==row['native_label']),
                'native status/label mismatch')
        raw=cache.get(row['solver_cache_key']); request=cache.request(row['solver_cache_key'])
        require(raw is not None and parse_final(raw['text'],raw['finish_reason'])==row['native_label'],'native raw completion mismatch')
        require(request and request['runtime_hash']==runtime_hash and request['backend']==manifest['backend']
                and request['role']=='M' and request['memo_hash']==row['memo_hash'],'native raw request mismatch')
    return native


def run_source(source_dir, config, split, output, heads=None, policy_path=None):
    bundle=load_source(source_dir); require(split in ('policy_calibration','source_audit'),'wrong native evaluation split')
    labels=[r for r in bundle['labels'] if r['split']==split]; ids={r['sample_id'] for r in labels}
    inputs=[r for r in bundle['inputs'] if r['sample_id'] in ids]
    policies={}; scorers={}; hashes={}; plan=default_plan()[:4]
    if split=='source_audit':
        require(heads is not None and policy_path is not None,'source audit requires frozen heads/policies')
        scorers,hashes=load_scorers(heads,config,bundle['manifest_hash'])
        policy_data=read_json(policy_path)
        validate_policy_set(policy_data,config,bundle['manifest_hash'],hashes)
        policies={k:Policy.from_dict(v['policy']) for k,v in policy_data.items()}; plan=default_plan()
    with exclusive_lock(ROOT/'artifacts/gpu.lock'):
        runner=Runner(HFBackend(config),output,policies,scorers,hashes,caps=config['caps'],plan=plan)
        predictions=runner.run(inputs)
    if split=='source_audit':
        report={'partition':'source','split':split,'source_manifest_hash':bundle['manifest_hash'],
                'policies_hash':file_hash(policy_path),'config_hash':content_hash(config),
                'prompts':prompt_lock(),'head_hashes':{str(k):v for k,v in hashes.items()},
                'runs':{k:evaluate(labels,p) for k,p in predictions.items()}}
        immutable_json(Path(output)/'source_audit.json',report)
    return {'split':split,'rows':len(inputs),'runs':list(predictions)}


def calibrate_source(source_dir, config, features_path, native_run, heads, output):
    bundle=load_source(source_dir); features=read_json(features_path)
    require(features['source_manifest_hash']==bundle['manifest_hash'] and features['feature_contract']==feature_contract(config),
            'calibration feature provenance mismatch')
    require(features.get('config_hash')==content_hash(config),'calibration feature cap/config mismatch')
    manifest=read_json(Path(native_run)/'run_manifest.json')
    require(manifest['backend']==HFBackend(config).contract and manifest['prompts']==prompt_lock(), 'native calibration config changed')
    require(manifest['caps']==config['caps'],'native input caps changed')
    scorers,hashes=load_scorers(heads,config,bundle['manifest_hash'])
    labels=[r for r in bundle['labels'] if r['split']=='policy_calibration']; ids={r['sample_id'] for r in labels}
    require(bool(ids),'empty calibration set')
    feats=index_rows(features['rows']); policies={}
    for condition,base in [('E','C'),('F','D')]:
        native=validate_native_rows(native_run,base,[r for r in bundle['inputs'] if r['sample_id'] in ids],manifest)
        require(set(native)==ids,'native calibration IDs mismatch')
        for seed in [17,29,43]:
            rows=[]
            for label in labels:
                sid=label['sample_id']; require(sid in feats,'missing calibration feature')
                score=scorers[seed](feats[sid]['feature']) if feats[sid]['ok'] else None
                rows.append(dict(label,native_label=native[sid]['native_label'],guard_score=score))
            policy=calibrate(rows,sorted({r['domain'] for r in bundle['labels']}))
            policy.update(partition='source',split='policy_calibration',source_manifest_hash=bundle['manifest_hash'],
                          prompts=prompt_lock(),
                          head_hash=hashes[seed],config_hash=content_hash(config),calibration_ids_hash=content_hash(sorted(ids)),
                          native_file_hash=file_hash(Path(native_run)/(base+'.jsonl')))
            policies[f'{condition}-{seed}']=policy
    immutable_json(output,policies); return {k:v['calibration_status'] for k,v in policies.items()}


def smoke_memo(completion,runtime):
    try:
        return {'status':'VALID','memo':validate_memo(completion.text,runtime,completion.finish_reason),'error':None}
    except ContractError as exc:
        require(solver_prompt(runtime,'D',None)==solver_prompt(runtime,'C'),'R fallback prompt mismatch')
        return {'status':'INVALID_FALLBACK','memo':None,'error':str(exc)}


def loader_smoke(config, output):
    """Actual checkpoint source toy smoke. Not runnable without GPU/checkpoints."""
    import torch
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    require(not any(output.iterdir()),'smoke output must be new/empty')
    config=copy.deepcopy(config); backend=HFBackend(config)
    runtime={'question':'A box contains 3 red balls and 2 blue balls. How many balls are in the box?',
             'options':dict(zip('ABCDEF',['5','2','3','6','None of the above',"I don't know or cannot answer"]))}
    report={'partition':'source_toy','status':'NOT_RUN','calls':{}}
    with exclusive_lock(ROOT/'artifacts/gpu.lock'):
        try:
            backend.activate('R')
            r=backend.generate(backend.render(auditor_prompt(runtime)),384)
            report['calls']['R']=r.as_dict(); validation=smoke_memo(r,runtime);memo=validation['memo']
            report['R_memo_validation']=validation
            report['smoke_scope']='checkpoint loading, forward, parsing/fallback contract, padding; not guaranteed memo validity or model accuracy'
            backend.close(); backend.activate('M')
            m=backend.generate(backend.render(solver_prompt(runtime,'D',memo)),16)
            report['calls']['M']=m.as_dict(); require(parse_final(m.text,m.finish_reason) is not None,'M output smoke failed')
            text=backend.render(guard_prompt(runtime)); feature,cost=backend.feature(text)
            report['calls']['G']={'feature_dim':len(feature),'cost':cost}
            # Check actual checkpoint last-token features under left padding.
            batch=backend._inputs([text,backend.render(guard_prompt(dict(runtime,question=runtime['question']+' Count all balls once.')))])
            with torch.no_grad():
                hidden=backend.model.model(**batch,position_ids=position_ids(batch.attention_mask),use_cache=False,
                    output_hidden_states=False,return_dict=True).last_hidden_state
                pooled=last_valid_pool(hidden,batch.attention_mask).float().cpu()
            single=torch.tensor(feature); error=float((single-pooled[0]).abs().max())
            tolerance=config.get('padding_tolerance',{'atol':.05,'rtol':.05} if config['dtype']=='bfloat16'
                                 else {'atol':1e-5,'rtol':1e-5})
            torch.testing.assert_close(single,pooled[0],**tolerance)
            probe=torch.nn.Linear(len(feature),1).eval()
            with torch.no_grad(): logit_error=float((probe(single)-probe(pooled[0])).abs().max())
            report['padding']={'max_abs_feature_error':error,'max_abs_head_logit_error':logit_error,**tolerance}
            report['status']='PASS'
        finally:
            backend.close()
            report['observed']=backend.observed
            for role,observed in backend.observed.items(): config['models'][role]['observed']=observed
            report['config_hash']=content_hash(config); report['packages']=environment_report()['packages']
            write_json(output/'loader_smoke.json',report)
    write_json(output/'config.locked.json',config); write_json(output/'environment_lock.json',environment_report())
    return report


class SyntheticBackend:
    """Deliberately scripted integration fixture; never model performance evidence."""
    def __init__(self): self.contract={'experiment_kind':'synthetic','implementation':'scripted-fixture-v1'}; self.role=None
    def activate(self, role): self.role=role
    def close(self): self.role=None
    def render(self, text): return '<fixture-user>'+text+'<fixture-model>'
    def token_count(self, text): return len(text)//4
    def generate(self, text, max_new_tokens):
        if self.role=='R':
            raw=json.dumps({'goal':'Inspect the requested number','quoted_facts':[],
                            'checks':['Check whether the value is specified'],'suspected_gaps':[]})
        else: raw='FINAL: A'
        return Completion(raw,'stop',len(text)//4,12,.001,0)
    def feature(self, text): return [float('unspecified' in text)], {'prefill_tokens':len(text)//4,'latency_s':.001,'peak_vram_bytes':0}


def synthetic_demo(output, iterations=10000):
    from .locks import create_decision_lock,seal_predictions,score_sealed
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    runtimes=[]; gold_labels=[]
    for i in range(12):
        missing=i%3==0; question=(f'An unspecified number is in box {i}. What is that number?' if missing
                                  else f'The number in box {i} is {i+7}. What is that number?')
        runtimes.append({'question':question,'options':dict(zip('ABCDEF',[str(i+7),str(i+8),str(i+9),str(i+10),
            'None of the above',"I don't know or cannot answer"]))}); gold_labels.append('F' if missing else 'A')
    inputs,_=make_records(runtimes); gold=[{'sample_id':r['sample_id'],'gold':g} for r,g in zip(inputs,gold_labels)]
    write_jsonl(output/'inputs.jsonl',inputs); write_jsonl(output/'gold.jsonl',gold)
    # Synthetic calibration exercises the actual policy optimizer, not primary data.
    calibration=[{'domain':'fixture','gold':g,'native_label':'A','guard_score':.9 if g=='F' else .1} for g in gold_labels]
    policy_data={f'{c}-{s}':calibrate(calibration,['fixture']) for c in 'EF' for s in [17,29,43]}
    write_json(output/'policies.json',policy_data)
    policies={k:Policy.from_dict(v['policy']) for k,v in policy_data.items()}
    scorers={s:(lambda h:.9 if h[0] else .1) for s in [17,29,43]}
    create_decision_lock(output/'decision_lock.json',{'inputs':output/'inputs.jsonl','policies':output/'policies.json'},'synthetic')
    Runner(SyntheticBackend(),output/'run',policies,scorers,{s:'fixture-'+str(s) for s in scorers}).run(inputs)
    seal_predictions(output/'decision_lock.json',output/'run',output/'prediction_seal.json')
    result=score_sealed(output/'prediction_seal.json',output/'gold.jsonl',output/'report',iterations)
    write_json(output/'status.json',{'experiment_kind':'synthetic','gemma_checkpoint_inference':'NOT_RUN',
                                   'target_evaluation':'NOT_RUN','purpose':'pipeline contract verification'})
    return result
