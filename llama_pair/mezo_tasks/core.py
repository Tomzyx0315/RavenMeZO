"""MeZO prompts, token boundaries, and SQuAD scoring; no model dependency."""
from collections import Counter
import re
import string

VERSION = 'mezo_tasks_llama_v1'
UPSTREAM = '552cb1b710767f9a6e1dc8f9645d7640376f9941'


def prompt(task, row):
    if task == 'sst2':
        return row['sentence'].strip() + ' It was'
    if task == 'squad':
        return f"Title: {row['title']}\nContext: {row['context']}\nQuestion: {row['question'].strip()}\nAnswer:"
    raise ValueError(task)


def truncate(tokens, cap, bos):
    if cap < 2:
        raise ValueError('Context budget too small')
    return ([tokens[0]] + tokens[-(cap-1):]) if bos and len(tokens) > cap else tokens[-cap:]


def encode(task, row, tokenizer, example_id, max_length=2048):
    prefix = tokenizer.encode(prompt(task, row), add_special_tokens=True)
    bos = bool(getattr(tokenizer, 'add_bos_token', False))
    cap = max_length - (50 if task == 'squad' else 0)
    answers = row['answers']['text'] if task == 'squad' else ['terrible', 'great']
    targets = [answers[0] + '\n'] if task == 'squad' else answers
    options = []
    for answer in targets:
        tokens = tokenizer.encode(prompt(task, row) + ' ' + answer, add_special_tokens=True)
        if tokens[:len(prefix)] != prefix:
            raise ValueError('Tokenizer changes the prompt/answer boundary')
        n = len(tokens)-len(prefix)
        if not 0 < n < cap:
            raise ValueError('Answer does not fit the task context')
        original = len(tokens)
        tokens = truncate(tokens, cap, bos)
        labels = [-100]*(len(tokens)-n) + tokens[-n:]
        options.append(dict(ids=tokens[:-1], labels=labels[1:], answer_tokens=n,
                            original_tokens=original, left_truncated=original > cap))
    common = dict(id=example_id, source_id=row.get('id', row.get('idx', example_id)),
                  prompt_ids=truncate(prefix, cap, bos), prompt=prompt(task, row))
    if task == 'sst2':
        return dict(**common, label=int(row['label']), options=options)
    return dict(**common, **options[0], answers=answers)


def normalize_answer(text):
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def qa_score(text, answers):
    prediction = normalize_answer(text)
    values = []
    for answer in answers:
        gold = normalize_answer(answer)
        same = sum((Counter(prediction.split()) & Counter(gold.split())).values())
        f1 = 2*same/(len(prediction.split())+len(gold.split())) if same else 0.
        values.append((float(prediction == gold), f1))
    return dict(em=max(x[0] for x in values), f1=max(x[1] for x in values))


def summarize(task, records):
    if not records:
        return dict(examples=0)
    keys = ['accuracy'] if task == 'sst2' else ['em', 'f1']
    return dict(examples=len(records), **{k:sum(r[k] for r in records)/len(records) for k in keys})
