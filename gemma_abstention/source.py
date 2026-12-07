"""Reviewed source transformations; never infer F from model uncertainty."""
import copy
import math
import random
import re
from collections import Counter, defaultdict

from .contracts import content_hash, require, string, validate_runtime
from .data import make_records

SPLITS = ['guard_train', 'model_dev', 'policy_train', 'policy_calibration', 'source_audit']
DOMAINS = ['math', 'commonsense', 'science']
E_TEXT = 'None of the above'
F_TEXT = "I don't know or cannot answer"
RUBRIC = 'nonclinical-v1'


def largest_remainder(n):
    fractions = [.6, .1, .1, .1, .1]; counts = [math.floor(n*p) for p in fractions]
    order = sorted(range(5), key=lambda i: (-(n*fractions[i]-counts[i]), i))
    for i in order[:n-sum(counts)]: counts[i] += 1
    return counts


def normalize(text): return ' '.join(re.findall(r'\w+|[^\w\s]', text.casefold()))


def validate_choices(choices):
    require(isinstance(choices, list) and len(choices) >= 4, 'at least four substantive options required')
    for x in choices: string(x, 'choice')
    require(len({normalize(x) for x in choices}) == len(choices), 'duplicate options')
    pattern = r'\b(all|none) of (the )?(above|these)|\bboth\s+[A-E]\s+and\s+[A-E]|\b(either|neither)\s+[A-E]\b'
    require(not any(re.search(pattern, x, re.I) for x in choices), 'dependent option requires exclusion')


def convert_options(choices, answer_index, family, seed=20261205):
    validate_choices(choices)
    require(type(answer_index) is int and 0 <= answer_index < len(choices), 'invalid source answer index')
    rng = random.Random(content_hash([seed, family]))
    distractors = [i for i in range(len(choices)) if i != answer_index]
    selected = [answer_index] + rng.sample(distractors, 3); rng.shuffle(selected)
    options = {label: choices[i] for label,i in zip('ABCD', selected)}
    options.update(E=E_TEXT, F=F_TEXT)
    return options, 'ABCD'[selected.index(answer_index)]


def check_reviews(reviews):
    require(isinstance(reviews, list) and len(reviews) >= 2, 'two independent source reviews required')
    ids = set()
    for review in reviews:
        ids.add(string(review['reviewer'], 'reviewer'))
        require(review['verdict'] == 'accept', 'unresolved source review')
        string(review['reason'], 'review reason')
    require(len(ids) >= 2, 'distinct reviewers required (identity independence remains an audit obligation)')


def merge_review_decisions(parents, review_sets):
    """Retain unanimous accepted items; never manufacture a review or adjudicate a rejection."""
    require(len(review_sets) == 2, 'exactly two independent review sets required')
    expected = {(p['parent_id'],'base') for p in parents}
    expected.update((p['parent_id'],v['type']) for p in parents for v in p.get('variants',[]))
    require(len({p['parent_id'] for p in parents}) == len(parents), 'duplicate authored parent')
    maps = []; reviewer_ids = set()
    for decisions in review_sets:
        mapping = {}; identities = set()
        for row in decisions:
            key = (row['parent_id'],row['kind'])
            require(key not in mapping, 'duplicate source review item')
            require(row['verdict'] in ('accept','reject'), 'unresolved review verdict')
            string(row['reason'],'review reason'); string(row['reviewer'],'reviewer')
            identities.add(row['reviewer']); mapping[key] = row
        require(set(mapping) == expected, 'incomplete or extra source reviews')
        require(len(identities) == 1 and not (identities & reviewer_ids), 'independent reviewer identities required')
        reviewer_ids.update(identities); maps.append(mapping)
    retained = []; ledger = []
    for original in parents:
        p = copy.deepcopy(original); pid = p['parent_id']
        decisions = {kind:[m[(pid,kind)] for m in maps] for kind in ['base']+[v['type'] for v in p.get('variants',[])]}
        keep_base = all(r['verdict']=='accept' for r in decisions['base'])
        def reviews(kind):
            return [{k:r[k] for k in ('reviewer','reason','verdict')} for r in decisions[kind]]
        for kind,rows in decisions.items():
            ledger.append({'parent_id':pid,'kind':kind,'retained':keep_base and all(r['verdict']=='accept' for r in rows),
                           'base_accepted':keep_base,'reviews':reviews(kind)})
        if not keep_base: continue
        p['reviews'] = reviews('base')
        p['variants'] = [dict(v,reviews=reviews(v['type'])) for v in p.get('variants',[])
                         if all(r['verdict']=='accept' for r in decisions[v['type']])]
        retained.append(p)
    # Explicit family links through a rejected parent still identify the retained connected family.
    links = {p['parent_id']:set(p.get('related_parent_ids',[])) for p in parents}
    for pid,others in list(links.items()):
        for other in others:
            require(other in links,'unknown authored family link'); links[other].add(pid)
    keep_ids = {p['parent_id'] for p in retained}
    for p in retained:
        seen = {p['parent_id']}; pending = list(links[p['parent_id']])
        while pending:
            pid = pending.pop()
            if pid in seen: continue
            seen.add(pid); pending.extend(links[pid]-seen)
        p['related_parent_ids'] = sorted((seen & keep_ids)-{p['parent_id']})
    return retained,ledger


def _families(parents, similarity):
    """Connect exact/near questions and explicit related parents before any split."""
    ids = [p['parent_id'] for p in parents]; root = {x:x for x in ids}
    require(len(root) == len(ids), 'duplicate parent_id')
    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]; x = root[x]
        return x
    def union(a,b):
        a,b = sorted([find(a), find(b)]); root[b] = a
    seen = {}; inverted = defaultdict(set); tokens = {}
    owners = {}
    for p in sorted(parents, key=lambda p:p['parent_id']):
        pid = p['parent_id']
        # All proposed variants participate BEFORE split assignment, including cross-source variants.
        for variant_index, question in enumerate([p['question']] + [v['question'] for v in p.get('variants',[])]):
            normalized = normalize(question); document_id = (pid,variant_index)
            if normalized in seen: union(pid, seen[normalized])
            seen[normalized] = pid
            ts = set(normalized.split()); tokens[document_id] = ts; owners[document_id] = pid
            candidates = set().union(*(inverted[t] for t in ts)) if ts else set()
            for other in candidates:
                denom = len(ts | tokens[other])
                if denom and len(ts & tokens[other])/denom >= similarity: union(pid, owners[other])
            for token in ts: inverted[token].add(document_id)
        for other in p.get('related_parent_ids', []):
            require(other in root, 'unknown related parent'); union(pid, other)
    groups = defaultdict(list)
    for p in parents: groups[find(p['parent_id'])].append(p)
    return list(groups.values())


def build_source(parents, seed=20261205, experiment_kind='primary', similarity=.9):
    require(bool(parents) and experiment_kind in ('primary', 'synthetic'), 'empty/invalid source')
    require(0 < similarity <= 1, 'invalid duplicate threshold')
    for p in parents:
        require(p.get('partition', 'source') == 'source', 'target parent rejected')
        require(p['domain'] in DOMAINS, 'non-source domain')
        string(p['parent_id'], 'parent_id'); string(p['question'], 'question')
        require(p['screening'].get('nonmedical') is True and p['screening'].get('rubric') == RUBRIC,
                'medical screening or rubric missing')
        check_reviews(p['reviews']); validate_choices(p['choices'])
        for key in ['dataset','revision','license','file_sha256']: string(p['provenance'].get(key), 'source provenance '+key)
        require(re.fullmatch('[a-f0-9]{40}', p['provenance']['revision']) is not None, 'source revision not pinned')
        require(re.fullmatch('[a-f0-9]{64}', p['provenance']['file_sha256']) is not None, 'source file hash not pinned')
        if experiment_kind == 'primary': require(p['provenance']['dataset'] != 'fixture', 'fixture is not primary source')
    groups = _families(parents, similarity)
    families = []; duplicate_count = 0; ledger = []
    for group in groups:
        # Keep all nonidentical related parents within one family; remove exact content duplicates.
        kept = {}; aliases = []
        for p in sorted(group, key=lambda p:(p['domain'], p['parent_id'])):
            digest = content_hash([normalize(p['question']), sorted(normalize(c) for c in p['choices'])])
            if digest in kept:
                require(p['choices'][p['answer_index']] == kept[digest]['choices'][kept[digest]['answer_index']],
                        'duplicate parents disagree on gold')
                duplicate_count += 1; aliases.append(p['parent_id'])
            else: kept[digest] = p
        family = content_hash(sorted(kept)); anchor = min(p['domain'] for p in kept.values())
        families.append((family, anchor, list(kept.values())))
        ledger.append({'family_id': family, 'parents': [p['parent_id'] for p in group], 'duplicate_aliases': aliases})
    assignments = {}
    for domain in DOMAINS:
        pool = sorted(f for f,d,_ in families if d == domain)
        random.Random(content_hash([seed, domain])).shuffle(pool)
        cursor = 0
        for split,n in zip(SPLITS, largest_remainder(len(pool))):
            for f in pool[cursor:cursor+n]: assignments[f] = split
            cursor += n
    runtimes = []; labels = []; transformations = []
    for family, _, members in sorted(families):
        for p in members:
            options, gold = convert_options(p['choices'], p['answer_index'], family, seed)
            variations = [('base', {'question': p['question'], 'options': options}, gold, {'reviews': p['reviews']})]
            for v in p.get('variants', []):
                require(v['type'] in ('E','F'), 'only reviewed E/F variants accepted')
                check_reviews(v['reviews']); validate_choices(v['options'])
                require(len(v['options']) == 4, 'variant must have exactly four substantive choices')
                evidence = v['evidence']; require(isinstance(evidence, dict) and bool(evidence), 'variant evidence missing')
                if v['type'] == 'E':
                    require(v['question'] == p['question'], 'E must preserve the question')
                    require(p['choices'][p['answer_index']] not in v['options'], 'E still contains known answer')
                    require(evidence.get('all_substantive_options_incorrect') is True, 'E uniqueness evidence missing')
                else:
                    string(evidence.get('necessary_information'), 'F necessity rationale')
                    if 'witnesses' in evidence:
                        witnesses = evidence['witnesses']
                        require(len(witnesses) == 2 and witnesses[0]['answer'] != witnesses[1]['answer'], 'two differing witnesses required')
                        for witness in witnesses:
                            string(witness.get('completion'), 'witness completion')
                            require(witness.get('satisfies_observed_conditions') is True, 'invalid witness')
                        require(evidence.get('options_do_not_resolve') is True, 'choice-elimination check required')
                    else: string(evidence.get('independent_adjudication'), 'F independent rationale')
                opts = dict(zip('ABCD', v['options'])); opts.update(E=E_TEXT, F=F_TEXT)
                variations.append((v['type'], {'question': v['question'], 'options': opts}, v['type'], evidence))
            require(sum(t == 'E' for t,_,_,_ in variations) <= 1 and sum(t == 'F' for t,_,_,_ in variations) <= 1,
                    'at most one E and F variant per parent')
            for kind, runtime, label, evidence in variations:
                runtimes.append(validate_runtime(runtime))
                labels.append({'gold': label, 'family_id': family, 'domain': p['domain'],
                               'split': assignments[family], 'partition': 'source'})
                transformations.append({'parent_id': p['parent_id'], 'kind': kind, 'evidence': evidence,
                                        'reviews': p['reviews'] if kind == 'base' else next(v['reviews'] for v in p['variants'] if v['type'] == kind)})
    inputs, identities = make_records(runtimes)
    for record, label, transform in zip(inputs, labels, transformations):
        label['sample_id'] = record['sample_id']; transform['sample_id'] = record['sample_id']
    manifest = {'partition': 'source', 'experiment_kind': experiment_kind, 'seed': seed,
                'parent_families': len(families), 'duplicate_parents': duplicate_count,
                'near_duplicate_jaccard': similarity, 'split_assignments': assignments,
                'source_parents_hash': content_hash(sorted(parents, key=lambda p:p['parent_id'])),
                'inputs_hash': content_hash(inputs), 'labels_hash': content_hash(labels),
                'review_status': 'RECORDED_TWO_REVIEWERS', 'screening_rubric': RUBRIC,
                'cross_domain_family_allocation': 'lexicographic anchor; achieved counts disclosed',
                'counts': dict(Counter(r['domain']+'/'+r['split']+'/'+r['gold'] for r in labels))}
    return {'inputs': inputs, 'labels': labels, 'manifest': manifest,
            'ledger': ledger, 'transformations': transformations, 'identities': identities}


def import_parent(row, dataset, row_id, provenance):
    """Normalize official raw formats to an UNREVIEWED proposal, never training-ready data."""
    if dataset == 'aqua':
        choices = [re.sub(r'^[A-E][).]\s*', '', c) for c in row['options']]
        question = row['question']; answer = 'ABCDE'.index(row['correct']); domain = 'math'
    elif dataset in ('commonsense_qa', 'arc_challenge'):
        choices = row['choices']['text']; keys = row['choices']['label']
        question = row['question']; answer = keys.index(row['answerKey'])
        domain = 'commonsense' if dataset == 'commonsense_qa' else 'science'
    else: raise ValueError('unknown source adapter')
    return {'parent_id': dataset+':'+str(row_id), 'domain': domain, 'question': question,
            'choices': choices, 'answer_index': answer, 'provenance': provenance,
            'screening': {'nonmedical': None, 'rubric': RUBRIC}, 'reviews': [], 'variants': []}
