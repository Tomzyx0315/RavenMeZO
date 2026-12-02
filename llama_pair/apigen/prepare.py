"""Freeze query-disjoint APIGen splits; tokenize without truncating answers."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from .core import VERSION, normalize_row, prompt, query_key, target

DATASET = 'Salesforce/xlam-function-calling-60k'
REVISION = '26d14ebfe18b1f7b524bd39b404b50af5dc97866'


def split_rows(rows, seed, dev_size, test_size):
    groups = defaultdict(list)
    for row in rows:
        groups[query_key(row['query'])].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    result = dict(train=[], dev=[], test=[])
    for key in keys:
        dest = 'dev' if len(result['dev']) < dev_size else 'test' if len(result['test']) < test_size else 'train'
        result[dest].extend(sorted(groups[key], key=lambda row:row['id']))
    if not result['train'] or len(result['dev']) < dev_size or len(result['test']) < test_size:
        raise ValueError('Insufficient distinct-query groups')
    return result


def encode(row, tokenizer, max_length):
    prefix = tokenizer.encode(prompt(row), add_special_tokens=True)
    answer = tokenizer.encode(target(row), add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(answer) > max_length + 1:
        return None
    tokens, labels = prefix + answer, [-100]*len(prefix) + answer
    return dict(**row, prompt_ids=prefix, ids=tokens[:-1], labels=labels[1:])


def prepare(raw_path, model_root, output, max_length=2048, seed=20261130, dev_size=512, test_size=1024):
    from transformers import AutoTokenizer
    raw_path, model_root, output = map(Path, (raw_path, model_root, output))
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output is nonempty; use the existing manifest or a new directory')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
        if (model_root/'dense'/name).read_bytes() != (model_root/'recurrent'/name).read_bytes():
            raise ValueError('Paired tokenizers differ')
    tokenizer = AutoTokenizer.from_pretrained(model_root/'dense', local_files_only=True)
    raw = json.loads(raw_path.read_text())
    if not isinstance(raw, list):
        raise ValueError('Expected the official JSON array')
    rows, rejected, seen = [], [], set()
    for item in raw:
        if item['id'] in seen:
            raise ValueError('Duplicate source ID')
        seen.add(item['id'])
        try:
            row = normalize_row(item)
        except (ValueError, TypeError, KeyError) as exc:
            rejected.append(dict(id=item['id'], reason=str(exc)))
            continue
        rows.append(row)
    # Assign every valid query group BEFORE length filtering; no query can cross splits.
    splits = split_rows(rows, seed, dev_size, test_size)
    output.mkdir(parents=True, exist_ok=True)
    stats, split_ids = {}, {}
    for split, examples in splits.items():
        encoded, too_long = [], []
        for row in examples:
            value = encode(row, tokenizer, max_length)
            if value is None:
                too_long.append(row['id'])
                if split != 'train':
                    # Evaluation keeps all held-out queries; report context feasibility explicitly.
                    prefix = tokenizer.encode(prompt(row), add_special_tokens=True)
                    answer = tokenizer.encode(target(row), add_special_tokens=False)+[tokenizer.eos_token_id]
                    tokens, labels = prefix+answer, [-100]*len(prefix)+answer
                    value = dict(**row, prompt_ids=prefix, ids=tokens[:-1], labels=labels[1:])
            if value is not None:
                encoded.append(value)
        (output/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in encoded))
        split_ids[split] = [r['id'] for r in encoded]
        stats[split] = dict(assigned=len(examples), kept=len(encoded), overlength_ids=too_long,
                           max_prompt_tokens=max(map(lambda r:len(r['prompt_ids']),encoded)),
                           max_target_tokens=max(sum(v!=-100 for v in r['labels']) for r in encoded),
                           max_input_tokens=max(len(r['ids']) for r in encoded),
                           call_counts=dict(Counter(str(len(r['calls'])) for r in encoded)))
    (output/'split_ids.json').write_text(json.dumps(split_ids,indent=2)+'\n')
    manifest = dict(dataset=DATASET, revision=REVISION, raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                    source_examples=len(raw), rejected=rejected, split_seed=seed,
                    split_policy='group normalized query; seeded shuffle; dev then test then train; filter training length after split',
                    max_train_length=max_length, scoring=VERSION, prompt_version='plain_completion_v1',
                    tokenizer_sha256=hashlib.sha256((model_root/'dense/tokenizer.json').read_bytes()).hexdigest(),
                    pad_id=tokenizer.eos_token_id, eos_id=tokenizer.eos_token_id, bos_id=tokenizer.bos_token_id,
                    stats=stats, test_evaluated=False)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw', required=True)
    p.add_argument('--model-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--max-length', type=int, default=2048)
    a=p.parse_args()
    print(json.dumps(prepare(a.raw,a.model_root,a.output,a.max_length),indent=2))
