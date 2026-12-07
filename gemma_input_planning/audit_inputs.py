"""Forensic CPU audit of saved model inputs; no inference or prediction edits."""
import json
import os
from datetime import datetime,timezone
from pathlib import Path

from gemma_abstention.contracts import content_hash,text_hash
from .core import PLAN_KEYS,planner_prompt,project,render_m,validate_plan
from .prepare import OUT,ROOT,STORAGE_DIR,rows,sha
from .runner import atomic_json


def extract(text,marker):
    assert marker in text,'required input block is absent'
    start=text.index(marker)+len(marker)
    return json.JSONDecoder().raw_decode(text[start:].lstrip())[0]


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['HF_HOME']=str(STORAGE_DIR/'cache')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from transformers import AutoTokenizer,AutoConfig
    latest=OUT/'small_smoke/p2_delimiter_fix_smoke18/worker_0'
    base_lock=json.loads((latest/'lock.json').read_text());tokens={};tokenizer_hashes={};context={}
    for role,key in [('S','R'),('M','M')]:
        p=Path(base_lock['config']['models'][key]['local_path'])
        assert p.exists()
        tok=AutoTokenizer.from_pretrained(str(p),local_files_only=True);tok.padding_side='left'
        tokens[role]=tok;tokenizer_hashes[role]=text_hash(tok.backend_tokenizer.to_str())
        assert tokenizer_hashes[role]==base_lock['observed'][role]['tokenizer_hash']
        cfg=AutoConfig.from_pretrained(str(p),local_files_only=True)
        context[role]=getattr(cfg,'text_config',cfg).max_position_embeddings
    inputs={r['sample_id']:r for r in rows(OUT/'development/smoke_inputs.jsonl')}
    all_inputs=rows(OUT/'development/inputs.jsonl');assert len(all_inputs)==592
    assert set(inputs)<={r['sample_id'] for r in all_inputs}
    names=['p0_smoke18','p1_schema_smoke18','p2_structured_smoke18','p2_delimiter_fix_smoke18']
    per_call=[];summaries={};evidence_hashes={};example={}
    for name in names:
        sub=OUT/'small_smoke'/name/'worker_0';lock=json.loads((sub/'lock.json').read_text())
        seal=json.loads((sub/'seal.json').read_text());assert content_hash(lock)==seal['contract_hash']
        assert sha(sub/'predictions.jsonl')==seal['prediction_sha256']
        pred=rows(sub/'predictions.jsonl');by={(r['sample_id'],r['condition']):r for r in pred}
        assert set(by)=={(sid,c) for sid in inputs for c in 'CD'}
        expected={};applied=[];fallback=[]
        for sid,record in inputs.items():
            x=project(record);c=by[sid,'C'];d=by[sid,'D']
            assert c['input_hash']==d['input_hash']==content_hash(x)
            expected[c['m_call_id']]=('M',render_m(x,'C'),x,None,sid,'C')
            assert d['planner_called']
            expected[d['s_call_id']]=('S',planner_prompt(x,lock['config']['candidate']),x,None,sid,'S')
            if d['plan_applied']:
                plan=validate_plan(d['plan_raw'],x,'stop')
                assert plan==d['plan'] and content_hash(plan)==d['plan_hash']
                expected[d['m_call_id']]=('M',render_m(x,'D',plan),x,plan,sid,'D')
                assert d['m_call_id']!=c['m_call_id'];applied.append(d)
            else:
                assert d['fallback_used'] and d['m_call_id']==c['m_call_id']
                assert d['prompt_hash']==c['prompt_hash'];fallback.append(d)
        existing=[];records=[]
        for p in (sub/'calls').glob('*.json'):
            obj=json.loads(p.read_text())
            if 'call' not in obj:continue
            c=obj['call'];cid=c['call_id'];existing.append(cid)
            assert content_hash(c)==obj['sha256'] and c['contract_hash']==seal['contract_hash']
            role,prompt,x,plan,sid,condition=expected[cid];tok=tokens[role]
            assert c['role']==role
            if role=='S':
                d=by[sid,'D'];assert c['text']==d['plan_raw']
                assert c['input_tokens']==d['s_input_tokens']
                if d['validation_pass']:assert validate_plan(c['text'],x,c['finish_reason'])==d['plan']
            else:assert c['input_tokens']==by[sid,condition]['m_input_tokens']
            assert lock['observed'][role]['tokenizer_hash']==tokenizer_hashes[role]
            rendered=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
            assert c['rendered_prompt']==rendered
            assert c['prompt_hash']==text_hash(rendered)
            assert extract(rendered,'ORIGINAL INPUT:\n')==x
            assert set(x)=={'question','options'} and set(x['options'])==set('ABCDEF')
            if condition=='D':
                delivered=extract(rendered,'UNVERIFIED AUXILIARY PLAN:\n')
                assert delivered==plan and set(delivered)==set(PLAN_KEYS)
            elif condition=='C':assert 'UNVERIFIED AUXILIARY PLAN:\n' not in rendered
            encoded=tok(rendered,add_special_tokens=False,padding=True,truncation=False,return_tensors='pt')
            actual_ids=encoded.input_ids[0].tolist();width=len(actual_ids)
            assert width==c['input_tokens']==int(encoded.attention_mask.sum())
            decoded=tok.decode(actual_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            assert decoded==rendered,'tokenizer round trip changed the input'
            assert extract(decoded,'ORIGINAL INPUT:\n')==x
            if plan is not None:assert extract(decoded,'UNVERIFIED AUXILIARY PLAN:\n')==plan
            cap=lock['config']['s_cap' if role=='S' else 'm_cap']
            assert width<=cap and width+c['budget']<=context[role]
            entry={'run':name,'sample_id':sid,'condition':condition,'call_id':cid,'role':role,
                   'input_tokens_recorded_and_recomputed':width,'configured_input_cap':cap,
                   'max_new_tokens':c['budget'],'model_context_limit':context[role],
                   'question_and_all_six_options_equal':True,'full_prompt_equal':True,
                   'tokenizer_round_trip_equal':True,'no_input_truncation':True,
                   'all_five_plan_fields_equal':True if plan is not None else None,
                   'reconstructed_input_ids_sha256':content_hash(actual_ids)}
            records.append(entry);per_call.append(entry);evidence_hashes[str(p.relative_to(ROOT))]=sha(p)
            if name==names[-1] and sid.startswith('5679b77'):
                example[condition]={'input_tokens':width,'prompt':rendered,'raw_output':c['text']}
        assert set(existing)==set(expected)
        limits={}
        for condition in ['S','C','D']:
            widths=[r['input_tokens_recorded_and_recomputed'] for r in records if r['condition']==condition]
            limits[condition]={'physical_calls':len(widths),'min':min(widths) if widths else None,'max':max(widths) if widths else None}
        summaries[name]={'unique_items':18,'physical_calls':len(records),'input_checks_passed':len(records),
                         'plan_applied':len(applied),'fallback_to_exact_C':len(fallback),
                         'plan_fields_delivered':list(PLAN_KEYS) if applied else [],'input_token_ranges':limits,
                         'empty_quotes_in_applied':sum(not r['plan']['quoted_facts'] for r in applied),
                         'empty_gaps_in_applied':sum(not r['plan']['suspected_gaps'] for r in applied)}
    result={'status':'PASS','checked_at_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'saved source smoke calls only','prepared_source_rows':592,'executed_unique_rows':18,
            'not_executed_source_rows':574,'physical_calls_checked':len(per_call),'runs':summaries,
            'GPU_used_for_audit':False,'model_inference_rerun':False,'sealed_predictions_modified':False,
            'evidence_limit':'Saved rendered prompts and generate-time tensor widths were checked against reconstructed inputs. Original full input tensor IDs were not saved; reconstructed ID hashes are not claimed as original runtime hashes. No inference about internal attention or causal use of each field.',
            'per_call':per_call,'raw_evidence_file_sha256':evidence_hashes}
    out=OUT/'input_audit_2026-12-08';out.mkdir(exist_ok=True)
    atomic_json(out/'evidence.json',result);atomic_json(out/'example_election_actual_calls.json',example)
    summary={k:v for k,v in result.items() if k not in ['per_call','raw_evidence_file_sha256']}
    atomic_json(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
