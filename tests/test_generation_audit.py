from raven_mezo.generation_audit import generate, score, summarize
from raven_mezo.evaluate import generate_one


class Tokenizer:
    def decode(self, ids, **kwargs):
        return ''.join({1: 'Reason. ', 2: '#### 7', 3: '\nQuestion: 999'}.get(i, 'x') for i in ids)


def test_budget_scoring_and_next_question():
    row = score([1, 2, 3], Tokenizer(), '#### 7', 1, 'next_question')
    assert not row['short']['correct']
    assert row['long']['correct']
    assert row['continued_beyond_short'] and not row['hit_long_limit']
    assert row['long']['prediction'] == '7'
    assert summarize([row])['short_wrong_long_correct'] == 1


def test_long_generation_matches_existing_cache_path(model):
    class NoStop:
        def decode(self, ids, **kwargs):
            return 'no boundary'
    expected = generate_one(model, [1, 3, 4], 42, -1, 5)
    actual, reason = generate(model, [1, 3, 4], 42, -1, NoStop(), 5)
    assert actual == expected
    assert reason == 'max_new_tokens'
    uncached, _ = generate(model, [1, 3, 4], 42, -1, NoStop(), 5, use_cache=False)
    assert uncached == actual


def test_question_boundary_stops_generation(model):
    class Stop:
        def decode(self, ids, **kwargs):
            return '\nQuestion:'
    ids, reason = generate(model, [1, 3, 4], 42, -1, Stop(), 5)
    assert len(ids) == 1
    assert reason == 'next_question'
