"""Inventory unused source candidates; never fabricate reviews, variants or gold."""
import hashlib
import json
import random
from collections import Counter

from gemma_abstention.contracts import content_hash
from gemma_abstention.source import normalize,validate_choices
from .prepare import OUT,ROOT,rows,sha,write_rows
from .runner import atomic_json


def near(tokens,other):
    if not tokens or not other:return tokens==other
    if min(len(tokens),len(other))/max(len(tokens),len(other))<.9:return False
    return len(tokens&other)/len(tokens|other)>=.9


def screen(candidates,exposed_questions,limit):
    old=[set(normalize(q).split()) for q in exposed_questions]
    selected=[];seen=[];counts=Counter()
    for r in candidates:
        if len(selected)>=limit:break
        counts['examined']+=1
        try:validate_choices(r['choices'])
        except ValueError:counts['choice_syntax_excluded']+=1;continue
        tokens=set(normalize(r['question']).split())
        if any(near(tokens,t) for t in old):counts['near_exposed']+=1;continue
        if any(near(tokens,t) for t in seen):counts['near_selected']+=1;continue
        selected.append(r);seen.append(tokens)
    counts['proposed']=len(selected)
    return selected,dict(counts)


def main():
    files=[ROOT/'data/source_authored'/n for n in ['math_author_ledger.json','math_author_generation.json',
           'commonsense_author_ledger.json','commonsense_candidate_order.json','science_author_ledger.json']]
    math,mathgen,common,commonorder,science=[json.loads(p.read_text()) for p in files]
    explicit={r['parent_id'] for r in math['decisions']}|{r['parent_id'] for r in common['inspections']}
    explicit.update(science['examined_parent_ids']);explicit.update(science['previewed_but_not_selected_or_fully_screened_ids'])
    # Previously displayed math ranks190..210 were not adjudicated but are exposed.
    order=list(range(mathgen['available_candidates']));random.Random(mathgen['seed']).shuffle(order)
    explicit.update('aqua:'+str(i) for i in order[:210])
    # Commonsense records say later previews existed without a complete upper bound.
    # Conservatively exclude the first1000 old-order IDs. This is not a claim that
    # exactly1000 were used, nor a proof of absence of all undocumented exposure.
    conservative=set(commonorder[:1000])-explicit
    excluded=explicit|conservative
    pools={};raw_hashes={};exposed_questions=[]
    for domain,folder in [('math','aqua'),('commonsense','commonsense_qa'),('science','arc_challenge')]:
        p=ROOT/'data/source_raw'/folder/'proposals.unreviewed.jsonl'
        pools[domain]=rows(p);raw_hashes[str(p)]=sha(p)
        exposed_questions.extend(r['question'] for r in pools[domain] if r['parent_id'] in excluded)
    old_inputs=ROOT/'artifacts/source/inputs.jsonl';old_labels=ROOT/'artifacts/source/labels.jsonl'
    exposed_questions.extend(r['question'] for r in rows(old_inputs))
    labels=rows(old_labels);stats={};references=[];prior_chosen=[]
    for domain,pool in pools.items():
        old_families=len({r['family_id'] for r in labels if r['domain']==domain})
        budget=max(0,300-old_families)
        candidates=[r for r in pool if r['parent_id'] not in excluded]
        candidates.sort(key=lambda r:hashlib.sha256(('input-planning-v1-source-20261207:'+r['parent_id']).encode()).hexdigest())
        chosen,counts=screen(candidates,exposed_questions+prior_chosen,budget)
        prior_chosen.extend(r['question'] for r in chosen)
        stats[domain]={'raw_parents':len(pool),'previous_development_families':old_families,
                       'known_or_conservatively_excluded_ids':len(pool)-len(candidates),
                       'remaining_ids_before_quality_checks':len(candidates),'remaining_family_budget':budget,
                       **counts,'accepted_new_families':0,'new_F_rows':0}
        for r in chosen:
            references.append({'parent_id':r['parent_id'],'domain':domain,
                               'question_choices_sha256':content_hash([r['question'],r['choices']]),
                               'status':'UNREVIEWED_CANDIDATE','split':None})
    out=OUT/'new_source_inventory';out.mkdir(parents=True,exist_ok=True)
    write_rows(out/'candidate_references.jsonl',references)
    report={'status':'CANDIDATES_ONLY_NOT_READY_FOR_SELECTION','seed':20261207,'near_jaccard':.9,
            'raw_files':raw_hashes,'exposure_files':{str(p):sha(p) for p in files+[old_inputs,old_labels]},
            'known_exposed_ids':len(explicit),'extra_conservative_exclusion_ids':len(conservative),
            'conservative_exclusion':'Commonsense old candidate-order positions1..1000; exact previous preview upper bound undocumented.',
            'candidates':len(references),'candidate_sha256':sha(out/'candidate_references.jsonl'),
            'domains':stats,'human_review_completed':False,'independent_gold_review_completed':False,
            'target_access':False,'model_calls':0,'new_transformed_rows':0,
            'limitations':['Lexical duplicate screening does not prove semantic independence.',
                          'No medical screening, answer correctness or F necessity has been accepted.',
                          'No source selection/audit split exists; construct variants and final families first.',
                          'No new UNKNOWN rows are available merely because candidate IDs were listed.']}
    atomic_json(out/'inventory.json',report)
    lines=['# 새 source 후보 재고 — 사용 가능 평가셋 아님','',
           '기존592문항은 개발 노출 자료다. 이전 작성·검토·미채택·표시 이력을 제외하고 원 자료에서 후보 ID를 선정했다. 원문과 기존 가중치는 복사하지 않았다.','',
           '| 도메인 | 원 부모 | 기존 개발 family | 이전 노출·보수적 제외 ID | 새 후보 ID | 새로 승인된 F |',
           '|---|---:|---:|---:|---:|---:|']
    for d,s in stats.items():lines.append(f"| {d} | {s['raw_parents']} | {s['previous_development_families']} | {s['known_or_conservatively_excluded_ids']} | {s['proposed']} | 0 |")
    lines+=['','도메인별300 family 한도에는 기존 개발 family도 포함했다. 후보 수를 유효 family 수나 UNKNOWN 수로 보고하지 않는다.',
            '', '수학의 이전 표시 범위210개, 과학의 검사·미선정 표시130개를 포함했다. 상식은 이전 표시 상한 기록이 불완전하여 기존 순서 첫1,000개를 보수적으로 제외했다. 이 수치는 정확히1,000개를 사용했다는 뜻이 아니다.',
            '', '정답이나 모델 출력으로 후보를 고르지 않았다. 질문·선택지 구조와 질문 토큰 Jaccard≥0.9 중복을 검사했다. 의미 중복, 비의료 여부, 원 정답 타당성, 정보 삭제 후 실제 답변 불가 여부는 아직 별도 검토가 필요하다.',
            '', '선택/감사 분할과 E/F 변형은 아직 만들지 않았다. 모든 변형·중복을 family로 묶은 뒤 최종 분할해야 한다. 인간 또는 독립 검토가 완료되었다고 주장하지 않는다.']
    (out/'report_ko.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'candidates':len(references),'domains':stats,'new_F_rows':0},ensure_ascii=False))


if __name__=='__main__':main()
