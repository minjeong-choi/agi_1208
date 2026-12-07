"""Gold-free two-pass runner; completed computations are reused on crash resume."""
import time
import math
from pathlib import Path

from .backend import Completion, InferenceFailure
from .contracts import (ContractError, FEATURE_VERSION, PARSER_VERSION, Policy, combine, content_hash,
                        parse_final, project_runtime_input, require, text_hash, valid_score, validate_memo)
from .prompts import auditor_prompt, guard_prompt, prompt_lock, solver_prompt
from .storage import Cache, append_event, exclusive_lock, immutable_json, write_jsonl


def default_plan():
    return [{'condition':c, 'head_seed':None, 'run_id':c} for c in 'ABCD'] + [
        {'condition':c, 'head_seed':s, 'run_id':f'{c}-{s}'} for c in 'EF' for s in [17,29,43]]


class Runner:
    def __init__(self, backend, output, policies=None, scorers=None, head_hashes=None, caps=None, plan=None):
        self.backend = backend; self.output = Path(output); self.output.mkdir(parents=True, exist_ok=True)
        self.cache = Cache(self.output/'cache'); self.events = self.output/'attempts.jsonl'
        self.policies = policies or {}; self.scorers = scorers or {}; self.head_hashes = head_hashes or {}
        self.caps = caps or {'R':4096,'M':8192,'G':4096}; self.plan = plan or default_plan()
        require(set(self.caps) == set('RMG') and all(type(x) is int and x > 0 for x in self.caps.values()), 'invalid caps')
        require(len({p['run_id'] for p in self.plan}) == len(self.plan), 'duplicate planned run')
        for run in self.plan:
            if run['condition'] in 'EF':
                require(run['run_id'] in self.policies, 'missing calibrated policy')
                require(run['head_seed'] in self.head_hashes, 'missing head hash')
                if self.policies[run['run_id']].mode == 'THRESHOLD':
                    require(run['head_seed'] in self.scorers, 'missing head scorer')

    def _compute(self, key, fn, prefill=0, request=None):
        cached = self.cache.get(key)
        if cached is not None:
            require(self.cache.request(key)==request,'cached request contract changed')
            append_event(self.events, {'event':'cache_hit','key':key,'time':time.time()})
            return cached
        append_event(self.events, {'event':'start','key':key,'time':time.time()})
        start = time.perf_counter()
        try:
            result = fn()
        except (InferenceFailure, TimeoutError) as exc:
            result = {'ok':False, 'failure_code':str(exc) or type(exc).__name__, 'text':'', 'finish_reason':'error',
                      'cost':{'prefill_tokens':prefill,'generated_tokens':0,'latency_s':time.perf_counter()-start,
                              'peak_vram_bytes':None, 'partial_output_tokens_unknown':True}}
            if getattr(exc,'cost',None) is not None: result['cost']=exc.cost
        self.cache.put(key, result, request)
        append_event(self.events, {'event':'complete','key':key,'time':time.time(),'ok':result['ok']})
        return result

    def _generation_request(self, runtime, prompt, role, memo_hash='EMPTY'):
        rendered = self.backend.render(prompt); count = self.backend.token_count(rendered)
        budget = 384 if role == 'R' else 16
        request = {'runtime_hash':content_hash(runtime), 'rendered_prompt_hash':text_hash(rendered),
            'memo_hash':memo_hash, 'backend':self.backend.contract, 'role':role,
            'cap':self.caps[role], 'decoding':{'do_sample':False,'max_new_tokens':budget,'seed':17},
            'parser_version':PARSER_VERSION}
        key=self.cache.key(request)
        return key,request,rendered,count,budget

    def _generation(self, runtime, prompt, role, memo_hash='EMPTY'):
        key,request,rendered,count,budget=self._generation_request(runtime,prompt,role,memo_hash)
        def call():
            if count > self.caps[role]:
                return {'ok':False,'failure_code':role+'_INPUT_CAP','text':'','finish_reason':'input_cap',
                        'cost':{'prefill_tokens':0,'input_tokens':count,'generated_tokens':0,'latency_s':0.,'peak_vram_bytes':0}}
            c = self.backend.generate(rendered,budget)
            cost = {k:v for k,v in c.as_dict().items() if k not in ('text','finish_reason')}
            return {'ok':c.finish_reason == 'stop','text':c.text,'finish_reason':c.finish_reason,
                    'failure_code':None if c.finish_reason == 'stop' else role+'_TERMINATION','cost':cost}
        return key, self._compute(key, call, count,request)

    def _auditor_batches(self, runtimes):
        size=getattr(self.backend,'auditor_batch_size',1)
        if size==1:return
        pending={}
        for runtime in runtimes.values():
            key,request,rendered,count,budget=self._generation_request(runtime,auditor_prompt(runtime),'R')
            if self.cache.get(key) is not None:
                require(self.cache.request(key)==request,'cached auditor request changed')
            elif count > self.caps['R']:
                self._generation(runtime,auditor_prompt(runtime),'R')
            else:pending[key]=(request,rendered,count,budget)
        keys=list(pending)
        for offset in range(0,len(keys),size):
            group=keys[offset:offset+size];batch_id=content_hash(group);start=time.perf_counter()
            for key in group:
                append_event(self.events,{'event':'start','key':key,'time':time.time(),'batch_id':batch_id,'batch_size':len(group)})
            try:
                completions=self.backend.generate_batch([pending[k][1] for k in group],384)
                require(len(completions)==len(group),'incomplete generation batch')
                results=[]
                for c in completions:
                    cost={k:v for k,v in c.as_dict().items() if k not in ('text','finish_reason')}
                    results.append({'ok':c.finish_reason=='stop','text':c.text,'finish_reason':c.finish_reason,
                        'failure_code':None if c.finish_reason=='stop' else 'R_TERMINATION','cost':cost})
            except (InferenceFailure,TimeoutError) as exc:
                results=[{'ok':False,'text':'','finish_reason':'error','failure_code':str(exc) or type(exc).__name__,
                    'cost':{'prefill_tokens':pending[k][2],'generated_tokens':None,'latency_s':time.perf_counter()-start,
                            'peak_vram_bytes':getattr(exc,'cost',{}).get('peak_vram_bytes') if getattr(exc,'cost',None) else None,
                            'partial_output_tokens_unknown':True,'batch_size':len(group)}} for k in group]
            for key,result in zip(group,results):
                self.cache.put(key,result,pending[key][0])
                append_event(self.events,{'event':'complete','key':key,'time':time.time(),'ok':result['ok'],'batch_id':batch_id})

    def _feature(self, runtime):
        rendered = self.backend.render(guard_prompt(runtime)); count = self.backend.token_count(rendered)
        request = {'runtime_hash':content_hash(runtime),'rendered_prompt_hash':text_hash(rendered),
            'backend':self.backend.contract,'role':'G','feature_version':FEATURE_VERSION,'cap':self.caps['G']}
        key=self.cache.key(request)
        def call():
            if count > self.caps['G']:
                return {'ok':False,'failure_code':'G_INPUT_CAP','feature':None,
                        'cost':{'prefill_tokens':0,'input_tokens':count,'latency_s':0.,'peak_vram_bytes':0}}
            h, cost = self.backend.feature(rendered)
            if not h or not all(type(x) in (int,float) and math.isfinite(x) for x in h):
                return {'ok':False,'feature':None,'cost':cost,'failure_code':'G_NONFINITE_FEATURE'}
            return {'ok':True,'feature':h,'cost':cost,'failure_code':None}
        return key, self._compute(key, call, count,request)

    def _score(self, feature_key, feature, seed):
        request={'feature_key':feature_key,'head_hash':self.head_hashes[seed],
                 'seed':seed,'feature_version':FEATURE_VERSION,'role':'G_SCORE'}
        key=self.cache.key(request)
        def call():
            if not feature['ok']:
                return {'ok':False,'score':None,'failure_code':feature['failure_code'],
                        'feature_cache_key':feature_key,'head_hash':self.head_hashes[seed]}
            score = self.scorers[seed](feature['feature'])
            return {'ok':valid_score(score),'score':score if valid_score(score) else None,
                    'failure_code':None if valid_score(score) else 'G_NONFINITE_SCORE',
                    'feature_cache_key':feature_key,'head_hash':self.head_hashes[seed]}
        result = self._compute(key, call,request=request)
        return key, result

    def run(self, inputs):
        inputs = sorted(inputs, key=lambda r:r['sample_id'])
        require(bool(inputs) and len({r['sample_id'] for r in inputs}) == len(inputs), 'empty/duplicate inference inputs')
        runtimes = {r['sample_id']:project_runtime_input(r) for r in inputs}
        manifest = {'input_hash':content_hash(inputs),'backend':self.backend.contract,'caps':self.caps,
                    'prompts':prompt_lock(),'heads':{str(k):v for k,v in self.head_hashes.items()},
                    'policies':{k:v.as_dict() for k,v in self.policies.items()},'plan':self.plan,
                    'semantic_retries':0,'batch_size':1,'auditor_batch_size':getattr(self.backend,'auditor_batch_size',1),
                    'concurrency':1,'warmup_calls':0}
        with exclusive_lock(self.output/'run.lock'):
            immutable_json(self.output/'run_manifest.json', manifest)
            try: return self._run(inputs, runtimes, manifest)
            finally: self.backend.close()

    def _run(self, inputs, runtimes, manifest):
        memos = {}; started = time.perf_counter()
        if any(p['condition'] in 'DF' for p in self.plan):
            self.backend.activate('R')
            self._auditor_batches(runtimes)
            for record in inputs:
                sid = record['sample_id']; runtime = runtimes[sid]
                key, result = self._generation(runtime,auditor_prompt(runtime),'R')
                try:
                    obj = validate_memo(result['text'],runtime,result['finish_reason'])
                    memos[sid] = {'memo':obj,'audit_status':'OK','failure_codes':[],'cache_key':key,'cost':result['cost']}
                except ContractError as exc:
                    memos[sid] = {'memo':None,'audit_status':'ERROR','failure_codes':[result.get('failure_code') or 'R_MEMO_INVALID'],
                                  'validation_error':str(exc),'cache_key':key,'cost':result['cost']}
            self.backend.close()
        self.backend.activate('M')
        output = {r['run_id']:[] for r in self.plan}
        needs_guard = any(self.policies[p['run_id']].mode == 'THRESHOLD' for p in self.plan if p['condition'] in 'EF')
        for record in inputs:
            sid = record['sample_id']; runtime = runtimes[sid]
            memo_info = memos.get(sid, {'memo':None,'audit_status':'NOT_USED','failure_codes':[],'cache_key':None,'cost':{}})
            memo = memo_info['memo']
            if memo is not None and self.backend.token_count(self.backend.render(solver_prompt(runtime,'D',memo))) > self.caps['M']:
                memo = None
                memo_info = dict(memo_info, memo=None, audit_status='ERROR', failure_codes=['R_MEMO_M_CAP'])
            feature_key, feature = self._feature(runtime) if needs_guard else (None, None)
            scores = {}
            for run in self.plan:
                c, seed, run_id = run['condition'],run['head_seed'],run['run_id']
                active_memo = memo if c in 'DF' else None
                memo_hash = content_hash(active_memo) if active_memo is not None else 'EMPTY'
                m_key, completion = self._generation(runtime,solver_prompt(runtime,c,active_memo),'M',memo_hash)
                native = parse_final(completion['text'],completion['finish_reason'])
                policy = self.policies[run_id] if c in 'EF' else Policy('NEVER')
                guard_key = None; score = None; guard_ok = False; guard_error = None
                if policy.mode == 'THRESHOLD':
                    if seed not in scores: scores[seed] = self._score(feature_key,feature,seed)
                    guard_key, result = scores[seed]
                    score,guard_ok,guard_error = result.get('score'),result['ok'],result.get('failure_code')
                prediction = combine(native,score,policy,guard_ok)
                audit = memo_info if c in 'DF' else {'audit_status':'NOT_USED','failure_codes':[],'cache_key':None,'cost':{}}
                prediction.update(sample_id=sid,condition=c,head_seed=seed, audit_status=audit['audit_status'],
                    guard_execution_status=('OK' if guard_ok else 'ERROR') if policy.mode == 'THRESHOLD' else 'NOT_USED',
                    guard_score=score, runtime_hash=content_hash(runtime),solver_cache_key=m_key,
                    memo_cache_key=audit['cache_key'],guard_cache_key=guard_key,memo_hash=memo_hash,
                    config_hash=content_hash(manifest),
                    cost={'M':completion['cost'],'R':audit['cost'],
                          'G':feature['cost'] if policy.mode == 'THRESHOLD' else {}})
                prediction['degraded'] = prediction['degraded'] or audit['audit_status'] == 'ERROR'
                prediction['failure_codes'] = sorted(set(prediction['failure_codes'] + audit['failure_codes']
                    + ([guard_error] if guard_error else [])
                    + ([completion.get('failure_code') or 'M_PARSE_INVALID'] if native is None else [])))
                output[run_id].append(prediction)
        for run_id, rows in output.items():
            path = self.output/(run_id+'.jsonl')
            if path.exists():
                from .storage import read_jsonl
                require(read_jsonl(path) == rows, 'completed predictions differ on resume')
            else: write_jsonl(path,rows)
        immutable_json(self.output/'memo_validation.json', memos)
        append_event(self.events, {'event':'run_complete','wall_time_s':time.perf_counter()-started,'time':time.time()})
        return output

    def extract_features(self, inputs):
        """Source-only caller is responsible for manifest/split validation before invocation."""
        rows = []
        self.backend.activate('M')
        try:
            for record in inputs:
                runtime = project_runtime_input(record); key,result = self._feature(runtime)
                rows.append(dict(result,sample_id=record['sample_id'],feature_cache_key=key))
        finally: self.backend.close()
        return rows
