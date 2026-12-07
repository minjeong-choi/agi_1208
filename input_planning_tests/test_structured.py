import json
import unittest

from gemma_input_planning.core import validate_plan
from gemma_input_planning.structured import StructuredPlan


class Characters:
    all_special_ids=[127]
    def __len__(self):return 128
    def encode(self,s,add_special_tokens=False):return list(map(ord,s))
    def decode(self,ids,**kwargs):return ''.join(map(chr,ids))


class MergedDelimiters(Characters):
    pieces=['","','",','"],','"}']
    def __len__(self):return 128+len(self.pieces)
    def encode(self,s,add_special_tokens=False):
        result=[]
        while s:
            match=next((p for p in self.pieces if s.startswith(p)),None)
            if match:result.append(128+self.pieces.index(match));s=s[len(match):]
            else:result.append(ord(s[0]));s=s[1:]
        return result
    def decode(self,ids,**kwargs):return ''.join(chr(i) if i<128 else self.pieces[i-128] for i in ids)


class GemmaLikeMerged(MergedDelimiters):
    # Ordered longest-first to mimic Gemma's actual BPE merges at JSON field
    # boundaries and punctuation-terminated prose endings.
    pieces=['":[{"','":[],','."],','"],"','":["','":"','","','[]}', '"}]}','}]}',
            '{"','":','[]','"],','."','",','"}]','}]','"]','"}']


class StructuredTests(unittest.TestCase):
    def setUp(self):
        self.x={'question':'The width is 6. What is the area?',
                'options':dict(zip('ABCDEF',['12','18','24','30','None of the above','Cannot answer']))}
        self.g=StructuredPlan(Characters(),self.x,0,[127])

    def plan(self,quote=False,gap=False):
        return {'goal':'Determine the area.','task_type':'compute',
                'quoted_facts':[{'source':'question','quote':'The width is 6.'}] if quote else [],
                'ordered_checks':['Check the relevant dimensions.','Check which result is supported.'],
                'suspected_gaps':[{'condition':'A height or equivalent constraint.',
                                   'why_it_matters':'Different heights permit different areas.'}] if gap else []}

    def accepts(self,s):
        prefix=[]
        for token in map(ord,s):
            if token not in self.g.allowed(prefix):return False
            prefix.append(token)
        return 127 in self.g.allowed(prefix)

    def test_empty_and_nonempty_gaps_are_both_reachable_and_valid(self):
        for gap in [False,True]:
            raw=json.dumps(self.plan(gap=gap),separators=(',',':'))
            self.assertTrue(self.accepts(raw));validate_plan(raw,self.x,'stop')

    def test_quotes_use_only_exact_named_original_field(self):
        raw=json.dumps(self.plan(quote=True),separators=(',',':'))
        self.assertTrue(self.accepts(raw));validate_plan(raw,self.x,'stop')
        self.assertFalse(self.accepts(raw.replace('The width is 6.','The width is 7.')))
        self.assertFalse(self.accepts(raw.replace('"source":"question"','"source":"options.A"')))

    def test_empty_strings_overlong_strings_and_early_eos_are_forbidden(self):
        prefix=list(map(ord,'{"goal":"'))
        self.assertNotIn(ord('"'),self.g.allowed(prefix))
        self.assertNotIn(127,self.g.allowed(prefix))
        prefix+=list(map(ord,'x'*120))
        self.assertEqual(self.g.allowed(prefix),[ord('"')])
        raw=json.dumps(self.plan(),separators=(',',':'))
        self.assertFalse(self.accepts(raw.replace('Determine the area.',' ')))

    def test_wrong_types_extra_fields_and_markdown_are_unreachable(self):
        p=self.plan();p['ordered_checks']=[1,2]
        self.assertFalse(self.accepts(json.dumps(p,separators=(',',':'))))
        p=self.plan();p['answer']='F'
        self.assertFalse(self.accepts(json.dumps(p,separators=(',',':'))))
        self.assertNotIn(ord('`'),self.g.allowed([]))

    def test_tokenizer_merged_closing_delimiters_remain_reachable(self):
        tokenizer=MergedDelimiters();grammar=StructuredPlan(tokenizer,self.x,0,[127])
        prefix=tokenizer.encode('{"goal":"Determine the area.')
        self.assertIn(128,grammar.allowed(prefix))  # a single token containing ","
        for gap in [False,True]:
            plan=self.plan(quote=True,gap=gap);dump=lambda x:json.dumps(x,separators=(',',':'))
            # Fixed enum/quote alternatives have their own registered encodings.
            # Free-prose endings must allow tokenizer-merged punctuation.
            chunks=['{"goal":'+dump(plan['goal'])+',"task_type":',dump(plan['task_type']),
                    ',"quoted_facts":',dump(plan['quoted_facts']),
                    ',"ordered_checks":'+dump(plan['ordered_checks'])+',"suspected_gaps":',
                    dump(plan['suspected_gaps'])+'}']
            raw=''.join(chunks);prefix=[]
            for token in sum([tokenizer.encode(s) for s in chunks],[]):
                self.assertIn(token,grammar.allowed(prefix));prefix.append(token)
            self.assertIn(127,grammar.allowed(prefix))
            validate_plan(raw,self.x,'stop')

    def test_canonical_gemma_boundary_and_punctuation_merges_are_accepted(self):
        tokenizer=GemmaLikeMerged();grammar=StructuredPlan(tokenizer,self.x,0,[127])
        tok_id=lambda p:128+tokenizer.pieces.index(p)
        for quote in [False,True]:
            for gap in [False,True]:
                raw=json.dumps(self.plan(quote=quote,gap=gap),separators=(',',':'))
                ids=tokenizer.encode(raw)
                prefix=[]
                for token in ids:
                    self.assertIn(token,grammar.allowed(prefix),f'rejected {tokenizer.decode([token])!r} after {tokenizer.decode(prefix)!r}')
                    prefix.append(token)
                self.assertIn(127,grammar.allowed(prefix))
                validate_plan(raw,self.x,'stop')
        # Verify key-value boundary tokens are simultaneously reachable without
        # forcing the empty-array '":' split ahead of the branch.
        p_facts=tokenizer.encode('{"goal":"Determine the area.","task_type":"compute","quoted_facts')
        allowed_facts=grammar.allowed(p_facts)
        self.assertIn(tok_id('":[{"'),allowed_facts)
        self.assertIn(tok_id('":[],'),allowed_facts)
        self.assertIn(tok_id('":'),allowed_facts)
        p_gaps=tokenizer.encode('{"goal":"Determine the area.","task_type":"compute","quoted_facts":[],"ordered_checks":["Check A.","Check B."],"suspected_gaps')
        allowed_gaps=grammar.allowed(p_gaps)
        self.assertIn(tok_id('":[{"'),allowed_gaps)
        self.assertIn(tok_id('":'),allowed_gaps)
        # Period-merged closing tokens must remain reachable at prose endings.
        p_check2=tokenizer.encode('{"goal":"Determine the area.","task_type":"compute","quoted_facts":[],"ordered_checks":["Check A.","Check B')
        self.assertIn(tok_id('."],'),grammar.allowed(p_check2))
        self.assertIn(tok_id('."'),grammar.allowed(p_check2))
        # Overlong prose ending with a period-merged quote must still be blocked.
        p_full=tokenizer.encode('{"goal":"'+'x'*120)
        self.assertNotIn(tok_id('."'),grammar.allowed(p_full))
        self.assertIn(tok_id('","'),grammar.allowed(p_full))
        # Empty prose ending with a period-merged quote must still be allowed only when head is non-blank.
        p_empty=tokenizer.encode('{"goal":"')
        self.assertNotIn(tok_id('","'),grammar.allowed(p_empty))
        self.assertIn(tok_id('."'),grammar.allowed(p_empty))


if __name__=='__main__':unittest.main()
