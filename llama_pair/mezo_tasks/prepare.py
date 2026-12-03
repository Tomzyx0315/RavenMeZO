"""Pin public datasets and reproduce MeZO's RandomState(0) train/dev sampling."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from .core import VERSION, UPSTREAM, encode

DATASETS = {'sst2':('nyu-mll/glue', 'sst2'), 'squad':('rajpurkar/squad', None)}


def split_indices(ntrain, ntest, seed=0):
    if ntrain < 1500:
        raise ValueError('Need 1,000 training and 500 held-out development examples')
    order = np.random.RandomState(seed).permutation(ntrain).tolist()[:1500]
    test = np.random.RandomState(seed).permutation(ntest).tolist()[:1000]
    return dict(train=order[:1000], dev=order[1000:], test=test)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--other-tokenizer',required=True)
    a=p.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    other=AutoTokenizer.from_pretrained(a.other_tokenizer,local_files_only=True)
    if tokenizer.get_vocab()!=other.get_vocab() or tokenizer.all_special_tokens!=other.all_special_tokens:
        raise ValueError('Paired models must share a tokenizer')
    for task,(dataset,subset) in DATASETS.items():
        out=a.output/task
        if out.exists() and any(out.iterdir()):
            raise ValueError(f'Refusing to overwrite {out}')
        revision=HfApi().dataset_info(dataset).sha
        d=load_dataset(dataset,subset,revision=revision)
        indices=split_indices(len(d['train']),len(d['validation']))
        out.mkdir(parents=True)
        stats={}
        for split,positions in indices.items():
            source=d['validation' if split=='test' else 'train']
            rows=[]
            for idx in positions:
                example_id=idx+(1000000 if split=='test' else 0)
                row=encode(task,source[idx],tokenizer,example_id)
                check=encode(task,source[idx],other,example_id)
                if row!=check:raise ValueError('Paired tokenizer encodings differ')
                rows.append(row)
            (out/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
            views=[o for r in rows for o in (r['options'] if task=='sst2' else [r])]
            stats[split]=dict(examples=len(rows),max_input_tokens=max(len(r['ids']) for r in views),
                             max_answer_tokens=max(r['answer_tokens'] for r in views),
                             left_truncated=sum(r['left_truncated'] for r in views))
        newline=tokenizer.encode('\n',add_special_tokens=False)
        if len(newline)!=1:raise ValueError('Expected a single newline stop token')
        manifest=dict(version=VERSION,task=task,dataset=dataset,subset=subset,revision=revision,
                      upstream_commit=UPSTREAM,sampling_seed=0,indices=indices,stats=stats,
                      pad_id=tokenizer.eos_token_id,eos_id=tokenizer.eos_token_id,newline_id=newline[0],
                      max_length=2048,max_new_tokens=50,
                      tokenizer_vocabulary_sha256=hashlib.sha256(json.dumps(tokenizer.get_vocab(),sort_keys=True).encode()).hexdigest(),
                      train_dev_source='disjoint samples from official train; official validation is final evaluation',
                      objective='two-label CE over average candidate log likelihoods' if task=='sst2' else 'answer plus newline token CE; prompt masked',
                      truncation='upstream left truncation, retaining BOS when present; reserve 50 tokens for SQuAD')
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps(dict(task=task,revision=revision,stats=stats)),flush=True)


if __name__=='__main__':main()
