import json
import unittest

from llama_pair.apigen.core import (canonical, completed_response, dumps, normalize_row,
                                    parse_response, prompt, score, target)
from llama_pair.apigen.prepare import encode, split_rows


TOOLS=[dict(name='weather',parameters={'city':{'type':'str'}}),dict(name='clock',parameters={})]
GOLD=[dict(name='weather',arguments={'city':'Paris'}),dict(name='clock',arguments={})]


class APIGenTests(unittest.TestCase):
    def test_call_order_and_json_key_order_do_not_change_exact(self):
        result=score(dumps({'tool_calls':GOLD[::-1]}),GOLD,TOOLS)
        self.assertTrue(result['exact']);self.assertFalse(result['ordered_exact'])

    def test_extra_or_missing_calls_fail(self):
        for calls in [GOLD[:1],GOLD+GOLD[:1]]:
            self.assertFalse(score(dumps({'tool_calls':calls}),GOLD,TOOLS)['exact'])

    def test_correct_names_do_not_hide_wrong_argument(self):
        calls=[dict(name='weather',arguments={'city':'London'}),GOLD[1]]
        result=score(dumps({'tool_calls':calls}),GOLD,TOOLS)
        self.assertTrue(result['names_exact']);self.assertFalse(result['exact'])

    def test_bool_is_not_a_number_and_arrays_keep_order(self):
        self.assertNotEqual(canonical(True),canonical(1))
        self.assertEqual(canonical(1),canonical(1.0))
        self.assertNotEqual(canonical([1,2]),canonical([2,1]))

    def test_recovery_never_selects_by_reference(self):
        correct=dumps({'tool_calls':GOLD})
        wrong=dumps({'tool_calls':[]})
        self.assertFalse(score(wrong+'\n'+correct,GOLD,TOOLS)['recovered_exact'])
        recovered=score('```json\n'+correct+'\n```',GOLD,TOOLS)
        self.assertFalse(recovered['exact']);self.assertTrue(recovered['recovered_exact'])

    def test_duplicate_keys_and_nonfinite_values_fail(self):
        for text in ['{"tool_calls":[],"tool_calls":[]}',
                     '{"tool_calls":[{"name":"clock","arguments":{"x":NaN}}]}']:
            with self.assertRaises(ValueError):parse_response(text)

    def test_empty_call_list_is_a_valid_abstention(self):
        self.assertTrue(score('{"tool_calls":[]}',[],TOOLS)['exact'])
        self.assertFalse(score('{"tool_calls":[]}',GOLD,TOOLS)['exact'])

    def test_stop_checks_whole_json_not_a_nested_complete_fragment(self):
        self.assertFalse(completed_response('{"tool_calls": [{"name":"clock","arguments":{}}'))
        self.assertTrue(completed_response('{"tool_calls": []}'))
        self.assertFalse(completed_response('Here is the response: {"tool_calls": []}'))
        self.assertTrue(completed_response('```json\n{"tool_calls": []}\n```'))

    def test_normalize_and_prompt_do_not_include_reference(self):
        row=normalize_row(dict(id=7,query='Weather please',tools=json.dumps(TOOLS),answers=json.dumps(GOLD)))
        self.assertNotIn('Paris',prompt(row))
        self.assertEqual(json.loads(target(row))['tool_calls'],GOLD)

    def test_duplicate_queries_stay_in_one_split(self):
        rows=[dict(id=i,query=f'query {i//2}') for i in range(20)]
        first=split_rows(rows,42,3,3)
        self.assertEqual(first,split_rows(rows,42,3,3))
        sets=[{r['query'] for r in values} for values in first.values()]
        self.assertTrue(all(not a&b for i,a in enumerate(sets) for b in sets[i+1:]))

    def test_label_shift_and_length_filter(self):
        class Tokenizer:
            eos_token_id=2
            def encode(self,text,add_special_tokens):return [1,10,11] if add_special_tokens else [20,21]
        row=dict(id=1,query='question',tools=TOOLS,calls=GOLD)
        value=encode(row,Tokenizer(),5)
        self.assertEqual(value['ids'],[1,10,11,20,21])
        self.assertEqual(value['labels'],[-100,-100,20,21,2])
        self.assertIsNone(encode(row,Tokenizer(),4))


if __name__=='__main__':unittest.main()
