from decimal import Decimal

from raven_mezo.data import encode_row, indices_for_step
from raven_mezo.evaluate import generate_one, number


class Tokenizer:
    eos_token_id = 2
    def encode(self, text, add_special_tokens):
        return ([1] if add_special_tokens else []) + [3 + ord(c) % 20 for c in text]


def test_shift_and_prompt_mask():
    row = encode_row({'question': 'Q', 'answer': 'A'}, Tokenizer(), 7, 1024)
    assert row['labels'][-2:] == [8, 2]
    assert all(v == -100 for v in row['labels'][:-2])
    assert len(row['ids']) == len(row['labels'])
    assert encode_row({'question': 'Q', 'answer': 'A'}, Tokenizer(), 7, 2) is None


def test_resumable_data_order():
    stream = sum([indices_for_step(7, 3, 42, i) for i in range(7)], [])
    assert sorted(stream[:7]) == list(range(7))
    assert sorted(stream[7:14]) == list(range(7))
    assert indices_for_step(7, 3, 42, 5) == stream[15:18]


def test_numeric_exact_match():
    assert number('reason 4; #### 1,234.00', True) == Decimal(1234)
    assert number('The answer is -3.5.') == Decimal('-3.5')
    assert number('No answer') is None
    assert number('123', True) is None


def test_cached_generation_matches_uncached(model):
    a = generate_one(model, [1, 3, 4], 42, -1, 5, use_cache=True)
    b = generate_one(model, [1, 3, 4], 42, -1, 5, use_cache=False)
    assert a == b
