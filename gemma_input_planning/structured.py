"""P2 source-development candidate: constrain tokens, never repair completions.

This is a narrower registered subset of the five-field schema: exactly two
checks, zero/one exact excerpt and zero/one freely worded suspected gap. A gap
is genuinely optional, not hard-coded empty. Free prose is printable ASCII;
quoted source text may be Unicode. Constraints operate in character space over
concatenation-safe vocabulary tokens so Gemma's canonical BPE merges across
field boundaries (e.g. '":[{"', '":"', '","', '."],') remain naturally reachable
without text repair.
"""
import json
import re
from collections import defaultdict

from .core import TASKS, runtime


def excerpts(x):
    x = runtime(x)
    result = []
    fields = [('question', x['question'])] + [('options.' + k, v) for k, v in x['options'].items()]
    for source, text in fields:
        pieces = [s.strip()[:140] for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]
        for quote in dict.fromkeys(pieces[:3] + pieces[-1:]):
            assert quote in text
            result.append({'source': source, 'quote': quote})
    return result


def _is_prose_char(c):
    return c.isascii() and c.isprintable() and c not in '"\\'


def _init_states(parts):
    if not parts:
        return [('done',)]
    kind, val = parts[0]
    if kind == 'lit':
        return [('lit', parts, 0)]
    if kind == 'choice':
        return [('choice', parts, val)]
    if kind == 'prose':
        return [('prose', parts, 0, False)]
    if kind == 'branch':
        out = []
        for alt in val:
            out.extend(_init_states(alt + parts[1:]))
        return out
    raise ValueError('unknown grammar part')


def _advance_state(state, s):
    if not s:
        return [state]
    kind = state[0]
    if kind == 'done':
        return []
    if kind == 'lit':
        _, parts, offset = state
        target = parts[0][1][offset:]
        if target.startswith(s):
            if len(s) == len(target):
                return _init_states(parts[1:])
            return [('lit', parts, offset + len(s))]
        if s.startswith(target):
            rem = s[len(target):]
            out = []
            for nxt in _init_states(parts[1:]):
                out.extend(_advance_state(nxt, rem))
            return out
        return []
    if kind == 'choice':
        _, parts, opts = state
        kept = []
        out = []
        for opt in opts:
            if opt.startswith(s):
                if len(s) == len(opt):
                    out.extend(_init_states(parts[1:]))
                else:
                    kept.append(opt[len(s):])
            elif s.startswith(opt):
                rem = s[len(opt):]
                for nxt in _init_states(parts[1:]):
                    out.extend(_advance_state(nxt, rem))
        if kept:
            out.append(('choice', parts, tuple(kept)))
        return out
    if kind == 'prose':
        _, parts, cur_len, has_text = state
        limit = parts[0][1]
        qpos = s.find('"')
        if qpos == -1:
            if cur_len + len(s) > limit:
                return []
            if not all(_is_prose_char(c) for c in s):
                return []
            if not (has_text or bool(s.strip())):
                return []
            return [('prose', parts, cur_len + len(s), True)]
        head = s[:qpos]
        tail = s[qpos:]
        if cur_len + len(head) > limit:
            return []
        if not all(_is_prose_char(c) for c in head):
            return []
        if not (has_text or bool(head.strip())):
            return []
        out = []
        for nxt in _init_states(parts[1:]):
            out.extend(_advance_state(nxt, tail))
        return out
    raise ValueError('unknown grammar state')


class _VocabIndex:
    def __init__(self, tokenizer, terminal_ids):
        self.special = set(tokenizer.all_special_ids) | set(terminal_ids)
        anchor_ids = tokenizer.encode('{', add_special_tokens=False)
        if len(anchor_ids) != 1 or tokenizer.decode(anchor_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != '{':
            raise ValueError('P2 requires a standalone opening-brace token')
        anchor = anchor_ids[0]
        self.safe = {}
        self.by_first = defaultdict(list)
        self.quote_tokens = []
        for token in range(len(tokenizer)):
            if token in self.special:
                continue
            s = tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if not s or '\ufffd' in s:
                continue
            if tokenizer.decode([anchor, token], skip_special_tokens=False, clean_up_tokenization_spaces=False) != '{' + s:
                continue
            self.by_first[s[0]].append((token, s))
            qpos = s.find('"')
            if qpos == -1:
                if all(_is_prose_char(c) for c in s):
                    self.safe[token] = (len(s), bool(s.strip()))
            else:
                head = s[:qpos]
                tail = s[qpos:]
                if all(_is_prose_char(c) for c in head) and all(c.isascii() and c.isprintable() for c in tail):
                    self.quote_tokens.append((token, len(head), bool(head.strip()), tail))
        self._safe_cache = {}
        self._closer_cache = {}

    def safe_allowed(self, remaining, has_text):
        key = (remaining, has_text)
        if key not in self._safe_cache:
            self._safe_cache[key] = [
                k for k, (length, meaningful) in self.safe.items()
                if length <= remaining and (has_text or meaningful)
            ]
        return self._safe_cache[key]

    def closers_for(self, next_parts):
        if next_parts not in self._closer_cache:
            next_states = _init_states(next_parts)
            self._closer_cache[next_parts] = [
                (tid, head_len, head_meaningful)
                for tid, head_len, head_meaningful, tail in self.quote_tokens
                if any(_advance_state(st, tail) for st in next_states)
            ]
        return self._closer_cache[next_parts]


class StructuredPlan:
    _vocab_cache = {}

    def __init__(self, tokenizer, x, width, terminal_ids):
        self.tokenizer = tokenizer
        self.width = width
        self.terminal_ids = sorted(terminal_ids)
        cachekey = (id(tokenizer), len(tokenizer), tuple(self.terminal_ids))
        if cachekey not in self._vocab_cache:
            self._vocab_cache[cachekey] = _VocabIndex(tokenizer, self.terminal_ids)
        self.vocab = self._vocab_cache[cachekey]

        dumps = lambda v: json.dumps(v, ensure_ascii=False, separators=(',', ':'))

        def choice(strings):
            strings = tuple(strings)
            if any(a == b[:len(a)] for i, a in enumerate(strings) for j, b in enumerate(strings) if i != j):
                raise ValueError('grammar alternatives must have unambiguous prefixes')
            return ('choice', strings)

        self.parts = (
            ('lit', '{"goal":"'),
            ('prose', 120),
            ('lit', '","task_type":"'),
            choice(TASKS),
            ('lit', '","quoted_facts":'),
            choice(['[]'] + [dumps([q]) for q in excerpts(x)]),
            ('lit', ',"ordered_checks":["'),
            ('prose', 140),
            ('lit', '","'),
            ('prose', 140),
            ('lit', '"],"suspected_gaps":'),
            ('branch', (
                (('lit', '[]}'),),
                (('lit', '[{"condition":"'), ('prose', 120), ('lit', '","why_it_matters":"'), ('prose', 160), ('lit', '"}]}')),
            )),
        )
        self.initial_states = _init_states(self.parts)

    def _states_for(self, tokens):
        if any(t in self.vocab.special for t in tokens):
            return []
        text = self.tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        states = self.initial_states
        if not text:
            return states
        nxt = []
        for st in states:
            nxt.extend(_advance_state(st, text))
        return nxt

    def allowed(self, tokens):
        states = self._states_for(list(tokens))
        if not states:
            return []
        if len(states) == 1 and states[0][0] == 'prose':
            _, parts, cur_len, has_text = states[0]
            remaining = parts[0][1] - cur_len
            safe_ids = self.vocab.safe_allowed(remaining, has_text)
            closing_ids = [
                tid for tid, head_len, head_meaningful in self.vocab.closers_for(parts[1:])
                if head_len <= remaining and (has_text or head_meaningful)
            ]
            return safe_ids + closing_ids
        out = set()
        for st in states:
            kind = st[0]
            if kind == 'done':
                out.update(self.terminal_ids)
            elif kind == 'prose':
                _, parts, cur_len, has_text = st
                remaining = parts[0][1] - cur_len
                out.update(self.vocab.safe_allowed(remaining, has_text))
                for tid, head_len, head_meaningful in self.vocab.closers_for(parts[1:]):
                    if head_len <= remaining and (has_text or head_meaningful):
                        out.add(tid)
            elif kind == 'lit':
                _, parts, offset = st
                ch = parts[0][1][offset]
                for tid, s in self.vocab.by_first.get(ch, ()):
                    if _advance_state(st, s):
                        out.add(tid)
            elif kind == 'choice':
                _, parts, opts = st
                first_chars = {opt[0] for opt in opts if opt}
                for ch in first_chars:
                    for tid, s in self.vocab.by_first.get(ch, ()):
                        if _advance_state(st, s):
                            out.add(tid)
        return sorted(out)

    def __call__(self, input_ids, scores):
        import torch
        allowed = self.allowed(input_ids[0, self.width:].tolist())
        if not allowed:
            raise ValueError('P2 grammar reached an invalid prefix')
        mask = torch.full_like(scores, float('-inf'))
        mask[:, allowed] = scores[:, allowed]
        return mask
