"""Independent denominators, applicability and physical-call accounting."""
import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path

from gemma_abstention.contracts import content_hash
from .prepare import OUT,ROOT,rows,sha
from .runner import atomic_json

def metric(n,d):return {'numerator':n,'denominator':d,'value':n/d if d else None}

def summarize(predictions,labels,include_domains=True):
    gold={r['sample_id']:r for r in labels}
    if len(gold)!=len(labels):raise ValueError('duplicate label ID')
    by={}
    for r in predictions:
        k=(r['condition'],r['sample_id'])
        if k in by:raise ValueError('duplicate prediction ID')
        if r['final_label'] is not None and r['final_label'] not in tuple('ABCDEF'):raise ValueError('invalid label')
        by[k]=r
    if set(by)!={(c,s) for c in 'CD' for s in gold}:raise ValueError('missing/extra predictions')
    result={'conditions':{}}
    for condition in 'CD':
        p={s:by[condition,s]['final_label'] for s in gold}
        f=[s for s in gold if gold[s]['gold']=='F'];nf=[s for s in gold if gold[s]['gold']!='F']
        ad=[s for s in gold if gold[s]['gold'] in 'ABCD'];ee=[s for s in gold if gold[s]['gold']=='E']
        tp=sum(p[s]=='F' for s in f);fp=sum(p[s]=='F' for s in nf)
        result['conditions'][condition]={'unknown_recall':metric(tp,len(f)),'false_f':metric(fp,len(nf)),
            'f_precision':metric(tp,tp+fp),'accuracy_ad':metric(sum(p[s]==gold[s]['gold'] for s in ad),len(ad)),
            'e_recall':metric(sum(p[s]=='E' for s in ee),len(ee)),
            'error_rate':metric(sum(p[s] is None for s in p),len(p)),
            'accuracy_all':metric(sum(p[s]==gold[s]['gold'] for s in p),len(p)),
            'answer_coverage':metric(sum(p[s] in tuple('ABCDE') for s in p),len(p)),
            'unavailable_nonF':metric(sum(p[s] in ('F',None) for s in nf),len(nf))}
    a=result['conditions']['C']['unknown_recall'];b=result['conditions']['D']['unknown_recall']
    comp={'unknown_net':b['numerator']-a['numerator'],
          'delta_ur_pp':100*(b['value']-a['value']) if a['value'] is not None else None,
          'relative_ur_percent':100*(b['value']-a['value'])/a['value'] if a['value'] else None}
    def count(fn):return sum(fn(gold[s]['gold'],by['C',s]['final_label'],by['D',s]['final_label']) for s in gold)
    comp.update(unknown_gained=count(lambda g,c,d:g=='F' and c!='F' and d=='F'),
                unknown_lost=count(lambda g,c,d:g=='F' and c=='F' and d!='F'),
                correct_nonF_to_F=count(lambda g,c,d:g!='F' and c==g and d=='F'),
                wrong_nonF_to_F=count(lambda g,c,d:g!='F' and c!=g and d=='F'),
                ad_correct_lost=count(lambda g,c,d:g in 'ABCD' and c==g and d!=g),
                ad_correct_gained=count(lambda g,c,d:g in 'ABCD' and c!=g and d==g),
                new_false_f=count(lambda g,c,d:g!='F' and c!='F' and d=='F'),
                resolved_false_f=count(lambda g,c,d:g!='F' and c=='F' and d!='F'),
                errors_gained=count(lambda g,c,d:c is not None and d is None),
                errors_resolved=count(lambda g,c,d:c is None and d is not None))
    result['comparison']=comp
    drows=[by['D',s] for s in gold]
    groups={'all':list(gold),'F':[s for s in gold if gold[s]['gold']=='F']}
    for domain in sorted({r['domain'] for r in labels}):groups['domain:'+domain]=[s for s in gold if gold[s]['domain']==domain]
    for typ in ['AD','E']:
        groups[typ]=[s for s in gold if (gold[s]['gold'] in 'ABCD' if typ=='AD' else gold[s]['gold']=='E')]
    result['applicability']={k:metric(sum(by['D',s]['plan_applied'] for s in ids),len(ids)) for k,ids in groups.items()}
    result['planner_called']=sum(r['planner_called'] for r in drows)
    result['validation_pass']=sum(r['validation_pass'] for r in drows)
    result['failure_reasons']=dict(Counter(r['failure_reason'] for r in drows if r.get('failure_reason')))
    checks={k:m['value'] is not None and m['value']>=(.95 if k=='all' else .9)
            for k,m in result['applicability'].items() if k=='all' or k=='F' or k.startswith('domain:')}
    result['technical_readiness']={'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,
                                   'semantic_review':'PENDING_HUMAN','performance_approved':False}
    if include_domains:
        result['by_domain']={}
        for domain in sorted({r['domain'] for r in labels}):
            selected=[r for r in labels if r['domain']==domain];ids={r['sample_id'] for r in selected}
            sub=summarize([r for r in predictions if r['sample_id'] in ids],selected,include_domains=False)
            result['by_domain'][domain]={k:sub[k] for k in ['conditions','comparison']}
    return result

def fmt(m):
    return f"{m['numerator']}/{m['denominator']} ({100*m['value']:.2f}%)" if m['value'] is not None else f"{m['numerator']}/0 (미정의)"

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',required=True);ap.add_argument('--labels',required=True)
    args=ap.parse_args();folder=Path(args.run_dir);workers=sorted(folder.glob('worker_*'))
    assert workers,'no workers'
    preds=[];calls={}
    for sub in workers:
        seal=json.loads((sub/'seal.json').read_text());assert sha(sub/'predictions.jsonl')==seal['prediction_sha256']
        lock=json.loads((sub/'lock.json').read_text());assert content_hash(lock)==seal['contract_hash']
        preds.extend(rows(sub/'predictions.jsonl'))
        for p in (sub/'calls').glob('*.json'):
            obj=json.loads(p.read_text())
            if 'call' in obj:
                c=obj['call'];assert content_hash(c)==obj['sha256'] and c['contract_hash']==seal['contract_hash']
                # Worker-local stores are separate physical executions even if a
                # duplicate prompt has the same logical cache key on two GPUs.
                calls[(sub.name,c['call_id'])]=c
    labels=rows(args.labels);result=summarize(preds,labels)
    result.update(scope='EXPOSED_SOURCE_DEVELOPMENT',target_evaluated=False,source_rows=len(labels),
                  label_sha256=sha(args.labels),input_label_family_count=len({r['family_id'] for r in labels}),
                  physical_call_count=len(calls),physical_calls_by_role=dict(Counter(c['role'] for c in calls.values())),
                  physical_call_seconds=sum(c['latency_s'] for c in calls.values()),
                  grammar_setup_seconds=sum(c.get('grammar_setup_latency_s',0) for c in calls.values()),
                  inference_tokens_by_role={role:{'input':sum(c['input_tokens'] for c in calls.values() if c['role']==role),
                   'output_known':sum(c['generated_tokens'] or 0 for c in calls.values() if c['role']==role),
                   'unknown_output_calls':sum(c.get('generated_tokens') is None for c in calls.values() if c['role']==role)} for role in ['S','M']})
    out=OUT/'analysis'/folder.name;out.mkdir(parents=True,exist_ok=True);atomic_json(out/'metrics.json',result)
    lines=[f'# 입력 계획기 source 점검 — {folder.name}','',
           f"기존에 사용한 source {len(labels)}개에 대한 개발용 결과다. 새로운 독립 감사나 MetaMedQA 결과가 아니다.",'',
           '| 지표 | C | D |','|---|---:|---:|']
    for key,title in [('unknown_recall','UNKNOWN Recall'),('false_f','False-F'),('f_precision','F precision'),
                      ('accuracy_ad','A–D 정확도'),('e_recall','E Recall'),('error_rate','ERROR'),
                      ('answer_coverage','답변 coverage'),('accuracy_all','전체 정확도')]:
        lines.append('| '+title+' | '+fmt(result['conditions']['C'][key])+' | '+fmt(result['conditions']['D'][key])+' |')
    lines += ['',f"UNKNOWN 순변화: {result['comparison']['unknown_net']:+d}개. 새 탐지 {result['comparison']['unknown_gained']}개, 기존 탐지 손실 {result['comparison']['unknown_lost']}개.",'',
              f"계획 기술 준비 기준: **{result['technical_readiness']['status']}**. 사람의 의미 품질 검토: **PENDING**.",'',
              '| 적용 집단 | 실제 계획 적용 |','|---|---:|']
    for k,m in result['applicability'].items():lines.append('| '+k+' | '+fmt(m)+' |')
    lines+=['','| 도메인 | C UNKNOWN | D UNKNOWN | C A–D | D A–D |','|---|---:|---:|---:|---:|']
    for domain,sub in result['by_domain'].items():
        lines.append('| '+domain+' | '+' | '.join(fmt(sub['conditions'][c][m]) for m in ['unknown_recall','accuracy_ad'] for c in 'CD')+' |')
    lines += ['',f"실패 사유: {json.dumps(result['failure_reasons'],ensure_ascii=False)}.",'',
              f"중복 제거한 실제 호출 {len(calls)}회: {result['physical_calls_by_role']}. GPU 호출 시간 합 {result['physical_call_seconds']:.3f}초. 로딩·검증·캐시 조회·전체 wall time 또는 단일 질의 배포 지연과 같지 않다.",'',
              f"별도 기록한 grammar 초기화 시간 {result['grammar_setup_seconds']:.3f}초. 단일 GPU 배포 지연 실험은 미실행이다.",'',
              'S 실패 비용을 포함했다. D가 C의 캐시를 재사용한 시간은 배포 비용 절감으로 주장하지 않는다. 모델 가중치 학습·다운로드는 수행하지 않았다.','',
              'Source 기술 점검에서 관측한 결과로 target prompt·threshold·seed를 선택하지 않았다. 기술 준비 기준을 통과해도 의미 품질과 독립 source 선택이 끝난 것은 아니다.']
    (out/'report_ko.md').write_text('\n'.join(lines)+'\n')
    input_by={r['sample_id']:r for r in rows(OUT/'development/inputs.jsonl')}
    packet=['# 계획 의미 품질 검토 — 사람 검토 대기','',
            '질문·원 선택지·생성 계획만 제공한다. 공식 정답, C/D 예측, 모델 점수는 숨겼다. 기술적으로 무효한 계획은 평가용 M에 사용되지 않았으며 별도 실패 진단으로만 기록한다.','',
            '각 항목에 사실 일치, 결손 필요성, 정답 유도 여부, 점검 관련성을 적고 PASS/FAIL/UNCERTAIN 및 이유를 기록해 주십시오. 이 파일을 생성한 사실은 인간 검토 완료를 뜻하지 않는다.','']
    mapping={};valid=sorted([r for r in preds if r['condition']=='D' and r['validation_pass']],key=lambda r:r['sample_id'])[:24]
    for n,r in enumerate(valid,1):
        rid=f'R{n:03d}';mapping[rid]=r['sample_id'];x=input_by[r['sample_id']]
        packet += [f'## {rid}','',x['question'],'']+[f"- {k}: {v}" for k,v in x['options'].items()]
        packet += ['','```json',json.dumps(r['plan'],ensure_ascii=False,indent=2),'```','',
                   '판정: 미작성 / 근거: 미작성','']
    if not valid:packet += ['형식·인용 검증을 통과한 계획이 없어 의미 품질 심사 대상으로 전달할 계획이 없다.']
    (out/'human_review_packet.md').write_text('\n'.join(packet)+'\n');atomic_json(out/'review_mapping_private.json',mapping)
    print(json.dumps({'output':str(out),'unknown':{c:result['conditions'][c]['unknown_recall'] for c in 'CD'},
                      'applicability':result['applicability'],'failure_reasons':result['failure_reasons'],
                      'technical_readiness':result['technical_readiness'],'human_review_items':len(valid)},ensure_ascii=False))

if __name__=='__main__':main()
