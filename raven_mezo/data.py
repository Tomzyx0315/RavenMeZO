import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import torch

from .estimators import seed_for
from .model import MODEL_ID, REVISION


def prompt(question):
    return f"Question: {question}\nAnswer: Let's think step by step.\n"


def encode_row(row, tokenizer, example_id, max_length):
    prefix = tokenizer.encode(prompt(row['question']), add_special_tokens=True)
    answer = tokenizer.encode(row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
    tokens = prefix + answer
    # Drop overlength training rows rather than silently discard their final numeric answer.
    if len(tokens) > max_length + 1:
        return None
    targets = [-100] * len(prefix) + answer
    return dict(id=example_id, ids=tokens[:-1], labels=targets[1:],
                question=row['question'], answer=row['answer'], prompt_ids=prefix)


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def indices_for_step(size, batch_size, seed, step):
    """Read a deterministic infinite stream of epoch permutations; supports exact resume."""
    start = step * batch_size
    result = []
    while len(result) < batch_size:
        epoch, offset = divmod(start, size)
        order = list(range(size))
        random.Random(seed + epoch).shuffle(order)
        part = order[offset:offset + batch_size - len(result)]
        result.extend(part)
        start += len(part)
    return result


def collate(rows, device, pad_id, state_seed, step=0):
    lengths = [len(r['ids']) for r in rows]
    ids = torch.full((len(rows), max(lengths)), pad_id, dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    for i, r in enumerate(rows):
        ids[i, :lengths[i]] = torch.tensor(r['ids'], device=device)
        labels[i, :lengths[i]] = torch.tensor(r['labels'], device=device)
    return dict(ids=ids, labels=labels, lengths=lengths,
                seeds=[seed_for(state_seed, step, r['id']) for r in rows])


def fingerprint(directory):
    h = hashlib.sha256()
    for name in ('manifest.json', 'train.jsonl', 'dev.jsonl', 'test.jsonl'):
        h.update((Path(directory) / name).read_bytes())
    return h.hexdigest()


def prepare():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='data/gsm8k')
    p.add_argument('--max-length', type=int, default=1024)
    p.add_argument('--dev-size', type=int, default=512)
    p.add_argument('--split-seed', type=int, default=20261124)
    args = p.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out} is nonempty; reuse it or choose a fresh path')
    revision = HfApi().dataset_info('openai/gsm8k').sha
    dataset = load_dataset('openai/gsm8k', 'main', revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    order = list(range(len(dataset['train'])))
    random.Random(args.split_seed).shuffle(order)
    dev = set(order[:args.dev_size])
    if not 0 < args.dev_size < len(order):
        raise ValueError('dev-size must leave some training examples')
    rows = {'train': [], 'dev': [], 'test': []}
    dropped = {'train': 0, 'dev': 0, 'test': 0}
    for source in ('train', 'test'):
        for i, row in enumerate(dataset[source]):
            split = 'test' if source == 'test' else ('dev' if i in dev else 'train')
            example_id = i + (1_000_000 if source == 'test' else 0)
            encoded = encode_row(row, tokenizer, example_id, args.max_length)
            if encoded is None:
                dropped[split] += 1
                if split == 'train':
                    continue
                # Retain ALL dev/test questions for generation. Truncate only their CE view.
                encoded = encode_row(row, tokenizer, example_id, 1_000_000)
                encoded['ids'] = encoded['ids'][:args.max_length]
                encoded['labels'] = encoded['labels'][:args.max_length]
            rows[split].append(encoded)
    out.mkdir(parents=True, exist_ok=True)
    for split, examples in rows.items():
        (out / f'{split}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in examples))
    manifest = dict(dataset='openai/gsm8k', dataset_revision=revision,
                    tokenizer=MODEL_ID, tokenizer_revision=REVISION,
                    pad_id=tokenizer.eos_token_id, eos_id=tokenizer.eos_token_id,
                    max_length=args.max_length, split_seed=args.split_seed,
                    counts={k: len(v) for k, v in rows.items()}, overlength=dropped,
                    training_target='Full answer including reasoning and #### final number; prompt masked',
                    dev_test_overlength='Retained for generation; CE view truncated',
                    prompt_template=prompt('{question}'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    prepare()
