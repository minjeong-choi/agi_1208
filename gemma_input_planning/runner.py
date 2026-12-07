"""Paired single-attempt execution with immutable physical-call records."""
import json
import os
import time
from pathlib import Path

from gemma_abstention.contracts import content_hash,text_hash
from .core import PlanInvalid,parse_answer,planner_prompt,project,render_m,validate_plan

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)

class CallStore:
    def __init__(self,path,contract_hash):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.contract=contract_hash
        lock=self.path/'contract.json'
        if lock.exists():
            if json.loads(lock.read_text())!={'contract_hash':contract_hash}:raise ValueError('call-store contract mismatch')
        else:atomic_json(lock,{'contract_hash':contract_hash})
        self.actual_ids=[]

    def invoke(self,backend,role,prepared,budget):
        key=content_hash({'role':role,'prompt':prepared['rendered'],'budget':budget,'contract':self.contract})
        path=self.path/(key+'.json')
        if path.exists():
            obj=json.loads(path.read_text());body=obj['call']
            if obj['sha256']!=content_hash(body) or body['call_id']!=key:raise ValueError('corrupt committed call')
            return body,False
        # An interrupted uncommitted attempt may be resumed, but never selected among outputs.
        with (self.path/'attempts.jsonl').open('a') as f:
            f.write(json.dumps({'call_id':key,'event':'START','time_ns':time.time_ns()})+'\n');f.flush();os.fsync(f.fileno())
        started=time.time_ns();result=backend.generate(role,prepared,budget)
        body=result|{'call_id':key,'role':role,'prompt_hash':text_hash(prepared['rendered']),
                     'rendered_prompt':prepared['rendered'],'contract_hash':self.contract,
                     'budget':budget,'started_ns':started,'ended_ns':time.time_ns()}
        atomic_json(path,{'call':body,'sha256':content_hash(body)})
        self.actual_ids.append(key)
        return body,True

def _prediction(sid,condition,x,prompt,prepared,call=None,new=False):
    label=parse_answer(call['text'],call['finish_reason']) if call else None
    return {'sample_id':sid,'condition':condition,'input_hash':content_hash(x),
            'prompt_hash':text_hash(prepared['rendered']),'native_label':label,'final_label':label,
            'status':'OK' if label is not None else 'ERROR','m_call_id':call['call_id'] if call else None,
            'm_actual_latency_s':call['latency_s'] if call and new else 0.,
            'm_reference_latency_s':call['latency_s'] if call else 0.,
            'm_input_tokens':prepared['input_tokens'],'m_output_tokens':call.get('generated_tokens') if call else 0,
            'm_raw':call['text'] if call else None,'finish_reason':call['finish_reason'] if call else 'base_context_overflow',
            'cache_reused':bool(call and not new),'planner_requested':False,'planner_called':False,
            'validation_pass':False,'plan_applied':False,'fallback_used':False,'failure_reason':None,
            's_call_id':None,'s_latency_s':0.,'s_actual_latency_s':0.,'s_input_tokens':0,'s_output_tokens':0,
            'validation_latency_s':0.,'plan_raw':None,'plan_hash':None,'plan':None}

def evaluate_pair(record,backend,store,config):
    x=project(record);sid=record['sample_id'];start=time.perf_counter()
    cp=render_m(x,'C');cprep=backend.prepare('M',cp,config['m_budget'])
    if not cprep['fits']:
        c=_prediction(sid,'C',x,cp,cprep);c['failure_reason']='base_context_overflow'
        d=dict(c,condition='D',fallback_used=True,cache_reused=True)
        return c,d
    cc,cnew=store.invoke(backend,'M',cprep,config['m_budget'])
    c=_prediction(sid,'C',x,cp,cprep,cc,cnew)
    if c['status']=='ERROR':c['failure_reason']='m_'+cc['finish_reason'] if cc['finish_reason']!='stop' else 'm_format'
    c['evaluation_wall_s']=time.perf_counter()-start
    # This is the paired experimental fallback, including reuse of C's finalized ERROR.
    d=dict(c,condition='D',planner_requested=True,fallback_used=True,cache_reused=True,
           m_actual_latency_s=0.,failure_reason=None)
    dstart=time.perf_counter()
    sp=planner_prompt(x,config['candidate']);sprep=backend.prepare('S',sp,config['s_budget'])
    if config['candidate']=='P2_STRUCTURED':sprep['runtime_input']=x
    d['s_input_tokens']=sprep['input_tokens']
    if not sprep['fits']:
        d.update(failure_reason='s_context_overflow',evaluation_wall_s=time.perf_counter()-dstart)
        return c,d
    sc,snew=store.invoke(backend,'S',sprep,config['s_budget'])
    d.update(planner_called=True,s_call_id=sc['call_id'],s_latency_s=sc['latency_s'],
             s_actual_latency_s=sc['latency_s'] if snew else 0.,s_output_tokens=sc.get('generated_tokens'),plan_raw=sc['text'])
    vstart=time.perf_counter()
    try:plan=validate_plan(sc['text'],x,sc['finish_reason'])
    except PlanInvalid as exc:
        d.update(failure_reason=exc.code,validation_detail=str(exc),validation_latency_s=time.perf_counter()-vstart,
                 evaluation_wall_s=time.perf_counter()-dstart)
        return c,d
    d.update(validation_pass=True,plan=plan,plan_hash=content_hash(plan),validation_latency_s=time.perf_counter()-vstart)
    dp=render_m(x,'D',plan);dprep=backend.prepare('M',dp,config['m_budget'])
    if not dprep['fits']:
        d.update(failure_reason='plan_context_overflow',evaluation_wall_s=time.perf_counter()-dstart)
        return c,d
    dc,dnew=store.invoke(backend,'M',dprep,config['m_budget'])
    label=parse_answer(dc['text'],dc['finish_reason'])
    d.update(prompt_hash=text_hash(dprep['rendered']),m_call_id=dc['call_id'],
             m_actual_latency_s=dc['latency_s'] if dnew else 0.,m_reference_latency_s=dc['latency_s'],
             m_input_tokens=dprep['input_tokens'],m_output_tokens=dc.get('generated_tokens'),
             m_raw=dc['text'],finish_reason=dc['finish_reason'],native_label=label,final_label=label,
             status='OK' if label is not None else 'ERROR',plan_applied=True,fallback_used=False,
             cache_reused=not dnew,evaluation_wall_s=time.perf_counter()-dstart)
    if label is None:d['failure_reason']='m_'+dc['finish_reason'] if dc['finish_reason']!='stop' else 'm_format'
    return c,d
