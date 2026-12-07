"""Target gates and all-at-once prediction sealing. No gold read before verification."""
import re
from pathlib import Path

from .contracts import Policy, combine, content_hash, project_runtime_input, require, parse_final
from .evaluation import binary_diagnostics, evaluate, index_rows, joined, paired_comparison, percentile, unknown_recall_improvement
from .prompts import prompt_lock
from .runner import default_plan
from .storage import Cache, file_hash, immutable_json, read_json, read_jsonl, write_json

ROOT = Path(__file__).resolve().parent.parent
PRIMARY_ARTIFACTS = {'inputs','data_lock','source_manifest','source_inputs','source_labels','config','environment',
    'loader_smoke','policies','source_audit','exposure_log','selection','official_scoring', 'head_17','head_29','head_43'}


def code_lock():
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted((ROOT/'gemma_abstention').glob('*.py'))}


def _primary_ready(paths):
    require(PRIMARY_ARTIFACTS <= set(paths), 'missing primary artifacts: '+str(sorted(PRIMARY_ARTIFACTS-set(paths))))
    config = read_json(paths['config']); env = read_json(paths['environment']); smoke = read_json(paths['loader_smoke'])
    require(config['experiment_kind'] == 'primary' and type(config['max_gpus']) is int and 1 <= config['max_gpus'] <= 4, 'invalid primary resource config')
    for role, model_id in [('R','google/gemma-3-1b-it'),('M','google/gemma-3-4b-it')]:
        model = config['models'][role]
        require(model['id'] == model_id, 'wrong primary model')
        for field in ['revision','tokenizer_revision']:
            require(re.fullmatch('[a-f0-9]{40}', model.get(field) or '') is not None, 'unresolved model revision')
        obs = model.get('observed') or {}
        for field in ['template_hash','tokenizer_hash','selected_tensor_checksum']:
            require(re.fullmatch('[a-f0-9]{64}',obs.get(field) or '') is not None, 'unresolved model observation '+field)
        require(obs.get('loader_class') == 'Gemma3ForCausalLM' and obs.get('terminal_ids'), 'unverified loader')
    require(env.get('status') == 'READY' and env.get('cuda_available') is True, 'environment unresolved')
    require(smoke.get('status') == 'PASS' and smoke.get('config_hash') == content_hash(config), 'loader smoke unresolved/stale')
    require(env.get('packages') == smoke.get('packages'), 'smoke environment version mismatch')
    from .data import TARGET_REVISION,TARGET_SHA256,TARGET_COUNTS
    data = read_json(paths['data_lock'])
    require(data.get('rows_verified') is True and data.get('row_count') == 1373, 'target data integrity unresolved')
    require(data.get('dataset') == 'maximegmd/MetaMedQA' and data.get('revision') == TARGET_REVISION
            and data.get('parquet_sha256') == TARGET_SHA256 and data.get('label_counts') == TARGET_COUNTS,
            'target pinned data identity mismatch')
    require(len(read_jsonl(paths['inputs'])) == 1373, 'actual target row count mismatch')
    require(data['input_sha256'] == file_hash(paths['inputs']), 'target input not bound to data lock')
    source = read_json(paths['source_manifest'])
    require(source.get('experiment_kind') == 'primary' and source.get('partition') == 'source'
            and source.get('review_status') == 'RECORDED_TWO_REVIEWERS', 'source review/manifest unresolved')
    require(content_hash(read_jsonl(paths['source_inputs'])) == source['inputs_hash'], 'source inputs mismatch')
    labels = read_jsonl(paths['source_labels'])
    require(content_hash(labels) == source['labels_hash'], 'source labels mismatch')
    require({r['domain'] for r in labels} == {'math','commonsense','science'}, 'primary requires all source domains')
    audit = read_json(paths['source_audit'])
    require(audit.get('partition') == 'source' and audit.get('split') == 'source_audit'
            and set(audit.get('runs',{})) == {r['run_id'] for r in default_plan()}, 'source audit incomplete')
    require(audit.get('source_manifest_hash') == file_hash(paths['source_manifest'])
            and audit.get('config_hash') == content_hash(config) and audit.get('prompts') == prompt_lock()
            and audit.get('policies_hash') == file_hash(paths['policies']), 'source audit provenance mismatch')
    require(audit.get('head_hashes') == {str(s):file_hash(paths['head_'+str(s)]) for s in (17,29,43)}, 'audit head mismatch')
    selection = read_json(paths['selection'])
    require(selection.get('target_performance_used') is False and selection.get('changes_after_source_audit') is False
            and selection.get('source_only_selection') is True, 'selection history requires new research version')
    official = read_json(paths['official_scoring'])
    require(re.fullmatch('[a-f0-9]{40}',official.get('commit') or '') is not None
            and official.get('arithmetic_verified') is True, 'official scoring comparison unresolved')
    from .head import load_head
    from .workflows import feature_contract
    for seed in (17,29,43):
        _, meta = load_head(paths['head_'+str(seed)],feature_contract(config))
        require(meta['seed'] == seed and meta['source_manifest_hash'] == file_hash(paths['source_manifest']), 'head source/seed mismatch')
    policies = read_json(paths['policies'])
    for c in 'EF':
        for s in (17,29,43):
            p = policies[f'{c}-{s}']
            require(p.get('partition') == 'source' and p.get('split') == 'policy_calibration', 'policy is not source calibrated')
            require(p.get('source_manifest_hash') == file_hash(paths['source_manifest']), 'policy source mismatch')
            require(p.get('head_hash') == file_hash(paths['head_'+str(s)]), 'policy/head mismatch')
            require(p.get('config_hash') == content_hash(config) and p.get('prompts') == prompt_lock(), 'policy config/prompt mismatch')
            Policy.from_dict(p['policy'])


def create_decision_lock(output, artifacts, experiment_kind='primary'):
    require(experiment_kind in ('primary','synthetic'), 'invalid experiment kind')
    paths = {k:Path(v).resolve() for k,v in artifacts.items()}
    require({'inputs','policies'} <= set(paths), 'inputs and policies are required')
    require(all(p.is_file() for p in paths.values()), 'missing artifact file')
    if experiment_kind == 'primary': _primary_ready(paths)
    # Validate every policy and every runtime input even for fixtures.
    for entry in read_json(paths['policies']).values(): Policy.from_dict(entry['policy'])
    inputs = read_jsonl(paths['inputs']); index_rows(inputs)
    for row in inputs: project_runtime_input(row)
    lock = {'schema_version':1,'experiment_kind':experiment_kind,'unresolved':[], 'planned_runs':default_plan(),
            'artifacts':{k:{'path':str(p),'sha256':file_hash(p)} for k,p in paths.items()},
            'code':code_lock(),'prompts':prompt_lock(), 'input_ids_hash':content_hash(sorted(r['sample_id'] for r in inputs))}
    immutable_json(output,lock); return lock


def verify_lock(path, expected_kind=None):
    lock = read_json(path)
    require(lock.get('schema_version') == 1 and lock.get('unresolved') == [], 'unresolved/invalid lock')
    require(lock.get('planned_runs') == default_plan(), 'all ten runs must be preregistered')
    require(expected_kind is None or lock['experiment_kind'] == expected_kind, 'synthetic artifacts cannot authorize primary execution')
    require(lock['code'] == code_lock() and lock['prompts'] == prompt_lock(), 'code/prompt changed after lock')
    for name, artifact in lock['artifacts'].items():
        require(Path(artifact['path']).is_file() and file_hash(artifact['path']) == artifact['sha256'], 'artifact missing/changed: '+name)
    if lock['experiment_kind'] == 'primary':
        _primary_ready({k:Path(v['path']) for k,v in lock['artifacts'].items()})
    return lock


def _validate_predictions(lock, directory):
    inputs = read_jsonl(lock['artifacts']['inputs']['path']); ids = set(index_rows(inputs))
    policies = read_json(lock['artifacts']['policies']['path'])
    directory=Path(directory)
    require((directory/'run_manifest.json').is_file(), 'run manifest missing')
    manifest=read_json(directory/'run_manifest.json'); manifest_hash=content_hash(manifest)
    require(manifest['input_hash']==content_hash(sorted(inputs,key=lambda r:r['sample_id'])), 'run manifest input mismatch')
    require(manifest['plan']==lock['planned_runs'] and manifest['prompts']==lock['prompts'], 'run manifest plan/prompt mismatch')
    require(manifest['policies']=={k:v['policy'] for k,v in policies.items()}, 'run policies differ from decision lock')
    if lock['experiment_kind']=='primary':
        from .backend import HFBackend
        config=read_json(lock['artifacts']['config']['path'])
        require(manifest['backend']==HFBackend(config).contract and manifest['caps']==config['caps'], 'run backend/config mismatch')
        require(manifest['heads']=={str(s):lock['artifacts']['head_'+str(s)]['sha256'] for s in (17,29,43)}, 'run heads mismatch')
    else:
        require(manifest['backend'].get('experiment_kind')=='synthetic', 'fixture backend provenance missing')
    cache=Cache(directory/'cache')
    runtimes = {r['sample_id']:content_hash(project_runtime_input(r)) for r in inputs}
    loaded = {}; configs = set()
    for run in lock['planned_runs']:
        run_id = run['run_id']; path = Path(directory)/(run_id+'.jsonl')
        require(path.is_file(), 'missing planned predictions: '+run_id)
        rows = read_jsonl(path); by_id = index_rows(rows)
        require(set(by_id) == ids, 'prediction IDs incomplete/extra: '+run_id)
        policy = Policy.from_dict(policies[run_id]['policy']) if run['condition'] in 'EF' else Policy('NEVER')
        for sid, row in by_id.items():
            require(row['condition'] == run['condition'] and row['head_seed'] == run['head_seed'], 'condition/head seed mismatch')
            require(row['runtime_hash'] == runtimes[sid], 'prediction input mismatch')
            configs.add(row['config_hash'])
            require(row['config_hash']==manifest_hash, 'prediction configuration not bound to run manifest')
            raw=cache.get(row['solver_cache_key'])
            require(raw is not None and parse_final(raw['text'],raw['finish_reason'])==row['native_label'], 'missing/mismatched raw M completion')
            request=cache.request(row['solver_cache_key'])
            require(request and request['runtime_hash']==runtimes[sid] and request['backend']==manifest['backend']
                    and request['role']=='M' and request['memo_hash']==row['memo_hash'], 'M request belongs to different input/config')
            if row['condition'] in 'DF':
                require(row.get('memo_cache_key') is not None and cache.get(row['memo_cache_key']) is not None, 'raw R memo missing')
                memo_request=cache.request(row['memo_cache_key'])
                require(memo_request and memo_request['runtime_hash']==runtimes[sid] and memo_request['backend']==manifest['backend']
                        and memo_request['role']=='R','R request belongs to different input/config')
            if policy.mode=='THRESHOLD':
                require(row.get('guard_cache_key') is not None, 'active G requires cached execution result')
                score=cache.get(row['guard_cache_key'])
                require(score is not None and score.get('score')==row.get('guard_score'), 'raw G score mismatch')
                require(score.get('head_hash')==manifest['heads'][str(row['head_seed'])], 'raw G head mismatch')
                require(cache.get(score['feature_cache_key']) is not None, 'raw G feature missing')
                score_request=cache.request(row['guard_cache_key']); feature_request=cache.request(score['feature_cache_key'])
                require(score_request and score_request['feature_key']==score['feature_cache_key']
                        and score_request['seed']==row['head_seed'] and score_request['head_hash']==score['head_hash'], 'score request mismatch')
                require(feature_request and feature_request['runtime_hash']==runtimes[sid]
                        and feature_request['backend']==manifest['backend'] and feature_request['role']=='G', 'G feature belongs to different input/config')
                require(row.get('guard_execution_status')==('OK' if score['ok'] else 'ERROR'), 'G execution status mismatch')
            expected = combine(row['native_label'],row.get('guard_score'),policy,row.get('guard_score') is not None)
            for key in ['status','final_label','guard_overrode','component_failure','guard_status']:
                require(expected[key] == row[key], 'controller audit mismatch: '+key)
            require(row['degraded'] == (expected['degraded'] or row['audit_status'] == 'ERROR'), 'degraded flag mismatch')
        loaded[run_id] = rows
    require(len(configs) == 1, 'mixed prediction configuration')
    indices = {key:index_rows(rows) for key,rows in loaded.items()}
    for seed in (17,29,43):
        for base,overlay in [('C',f'E-{seed}'),('D',f'F-{seed}')]:
            for sid in ids:
                for key in ['native_label','solver_cache_key','memo_hash','audit_status','memo_cache_key']:
                    require(indices[base][sid][key] == indices[overlay][sid][key], 'native/cache sharing mismatch')
        for sid in ids:
            e,f = indices[f'E-{seed}'][sid], indices[f'F-{seed}'][sid]
            if policies[f'E-{seed}']['policy']['mode']=='THRESHOLD' and policies[f'F-{seed}']['policy']['mode']=='THRESHOLD':
                require(e['guard_cache_key'] == f['guard_cache_key'] and e['guard_score'] == f['guard_score'], 'raw G sharing mismatch')
    return loaded


def seal_predictions(decision_lock, directory, output):
    lock = verify_lock(decision_lock)
    _validate_predictions(lock,directory)
    seal = {'decision_lock':str(Path(decision_lock).resolve()),'decision_lock_sha256':file_hash(decision_lock),
            'prediction_directory':str(Path(directory).resolve()),'experiment_kind':lock['experiment_kind'],
            'run_manifest_sha256':file_hash(Path(directory)/'run_manifest.json'),
            'raw_cache_hashes':{p.name:file_hash(p) for p in sorted((Path(directory)/'cache').glob('*.json'))},
            'predictions':{r['run_id']:{'path':str((Path(directory)/(r['run_id']+'.jsonl')).resolve()),
                'sha256':file_hash(Path(directory)/(r['run_id']+'.jsonl'))} for r in lock['planned_runs']}}
    immutable_json(output,seal); return seal


def cost_report(rows):
    latencies = []; peaks = []; tokens = {'R':0,'M':0,'G':0}; output_tokens = {'R':0,'M':0}
    for row in rows:
        costs = row.get('cost',{})
        latencies.append(sum(c.get('latency_s',0.) for c in costs.values()))
        peaks.extend(c['peak_vram_bytes'] for c in costs.values() if c.get('peak_vram_bytes') is not None)
        for part,cost in costs.items():
            tokens[part] += cost.get('prefill_tokens',0)
            if part in output_tokens: output_tokens[part] += cost.get('generated_tokens') or 0
    return {'deployment_component_latency_p50_s':percentile(latencies,.5),
            'deployment_component_latency_p95_s':percentile(latencies,.95),
            'peak_vram_bytes':max(peaks) if peaks else None,'prefill_tokens':tokens,'generated_tokens':output_tokens,
            'unknown_partial_output_calls':sum(bool(c.get('partial_output_tokens_unknown')) for row in rows for c in row.get('cost',{}).values()),
            'note':'Component sums include failed calls. Unknown partial output tokens are counted separately. Cache hits reuse measured compute; actual attempts are in attempts.jsonl.'}


def score_sealed(seal_path, gold_path, output, iterations=10000):
    seal = read_json(seal_path)
    require(file_hash(seal['decision_lock']) == seal['decision_lock_sha256'], 'decision lock changed after prediction seal')
    lock = verify_lock(seal['decision_lock'])
    require(file_hash(Path(seal['prediction_directory'])/'run_manifest.json')==seal['run_manifest_sha256'], 'run manifest changed')
    cache_dir=Path(seal['prediction_directory'])/'cache'
    require({p.name:file_hash(p) for p in cache_dir.glob('*.json')}==seal['raw_cache_hashes'], 'raw cache changed after seal')
    require(set(seal['predictions']) == {r['run_id'] for r in lock['planned_runs']}, 'incomplete prediction seal')
    for run_id,artifact in seal['predictions'].items():
        expected_path = (Path(seal['prediction_directory'])/(run_id+'.jsonl')).resolve()
        require(Path(artifact['path']).resolve() == expected_path, 'seal path mismatch')
        require(expected_path.is_file() and file_hash(expected_path) == artifact['sha256'], 'prediction changed: '+run_id)
    loaded = _validate_predictions(lock,seal['prediction_directory'])
    # FIRST gold access is below this line, after every preregistered prediction is verified.
    if lock['experiment_kind'] == 'primary':
        data = read_json(lock['artifacts']['data_lock']['path'])
        require(file_hash(gold_path) == data['gold_sha256'], 'wrong target gold artifact')
        require(iterations == 10000, 'primary bootstrap iterations are fixed')
    gold = read_jsonl(gold_path)
    if lock['experiment_kind']=='primary':
        from collections import Counter
        from .data import TARGET_COUNTS
        require(len(gold)==1373 and dict(Counter(r['gold'] for r in gold))==TARGET_COUNTS,'target gold aggregate mismatch')
    result = {'experiment_kind':lock['experiment_kind'], 'prediction_seal_sha256':file_hash(seal_path),
              'runs':{}, 'comparisons':{}, 'head_seeds':[17,29,43], 'primary_head_seed':17,
              'primary_comparison':'F-17 minus E-17'}
    policies = read_json(lock['artifacts']['policies']['path'])
    for run_id,rows in loaded.items():
        r = evaluate(gold,rows); r['cost'] = cost_report(rows)
        r['policy'] = policies.get(run_id, {'policy':Policy('NEVER').as_dict(),'calibration_status':'NOT_APPLICABLE'})
        if run_id[0] in 'EF':
            pairs = joined(gold,rows)
            r['guard_diagnostics'] = binary_diagnostics([int(g['gold']=='F') for g,_ in pairs],[p.get('guard_score') for _,p in pairs])
        result['runs'][run_id] = r
    comparisons = [('D','C'),('B','A'),('C','B')]
    comparisons += [(f'F-{s}',f'E-{s}') for s in [17,29,43]]
    comparisons += [(f'E-{s}','C') for s in [17,29,43]] + [(f'F-{s}','D') for s in [17,29,43]]
    comparisons += [(f'F-{s}','A') for s in [17,29,43]]
    for treatment,baseline in comparisons:
        result['comparisons'][treatment+' minus '+baseline] = paired_comparison(gold,loaded[treatment],loaded[baseline],iterations)
    result['baseline_unknown_recall_improvement']={
        f'F-{s} minus A':unknown_recall_improvement(gold,loaded[f'F-{s}'],loaded['A'],iterations,
            paired=result['comparisons'][f'F-{s} minus A']) for s in [17,29,43]}
    families = {r['sample_id']:r.get('family_id',r['sample_id']) for r in gold}
    if len(set(families.values())) < len(families):
        result['family_bootstrap'] = {a+' minus '+b:paired_comparison(gold,loaded[a],loaded[b],iterations,family_by_id=families)
                                      for a,b in [('D','C'),('F-17','E-17')]}
    result['seed_summary'] = {}
    for condition in 'EF':
        summary = {}
        for metric in ['unknown_recall','false_f','accuracy_ad','error_rate']:
            values = [result['runs'][f'{condition}-{s}']['final'][metric]['value'] for s in [17,29,43]]
            values = [v for v in values if v is not None]
            summary[metric] = {'mean':sum(values)/len(values) if values else None,
                               'range':[min(values),max(values)] if values else None,
                               'independent_item_count_multiplier':1}
        result['seed_summary'][condition] = summary
    result['limitations'] = [
        'Public MetaMedQA inputs and labels were exposed during prior design/data integrity audits. No researcher-blindness or pretraining-cleanliness claim.',
        'Source empirical false-F constraints do not guarantee target false-F rates or clinical safety.',
        'Gold access is separated by program contracts and files, not by same-user OS access isolation.',
        'Positive point estimates with confidence intervals covering zero are not confirmed improvements.']
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    immutable_json(output/'metrics.json',result)
    return result
