"""Retokenize the existing splits without changing any example or its ID."""
import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from raven_mezo.data import encode_row, fingerprint, load_rows
from .model import SOURCES


def prepare(source, model_root, output):
    source, model_root, output = map(Path,(source,model_root,output))
    if output.exists() and any(output.iterdir()):
        manifest=json.loads((output/'manifest.json').read_text())
        if manifest['source_data_sha256'] != fingerprint(source):
            raise ValueError('Original data changed')
        return manifest
    for name in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json'):
        a,b=(model_root/family/name for family in ('dense','recurrent'))
        if a.read_bytes()!=b.read_bytes():
            raise ValueError(f'Tokenizers differ: {name}')
    tokenizer=AutoTokenizer.from_pretrained(str(model_root/'dense'),local_files_only=True)
    rows={}
    for split in ('train','dev','test'):
        original=load_rows(source/f'{split}.jsonl')
        rows[split]=[encode_row(r,tokenizer,r['id'],1024) for r in original]
        if any(r is None for r in rows[split]):
            raise ValueError(f'Llama tokenizer produces overlength {split} rows; do not silently alter the split')
        if [r['id'] for r in rows[split]] != [r['id'] for r in original]:
            raise ValueError('Split/order changed')
    original_manifest=json.loads((source/'manifest.json').read_text())
    manifest=dict(original_manifest,tokenizer=SOURCES['dense']['model_id'],
                  tokenizer_revision=SOURCES['dense']['revision'],
                  source_data_sha256=fingerprint(source),pad_id=tokenizer.eos_token_id,
                  eos_id=tokenizer.eos_token_id,bos_id=tokenizer.bos_token_id,
                  counts={k:len(v) for k,v in rows.items()},overlength={k:0 for k in rows},
                  max_tokens={k:max(len(r['ids']) for r in v) for k,v in rows.items()},
                  tokenizer_sha256=hashlib.sha256((model_root/'dense/tokenizer.json').read_bytes()).hexdigest())
    output.mkdir(parents=True,exist_ok=True)
    for split,examples in rows.items():
        (output/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in examples))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True)
    p.add_argument('--model-root',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    print(json.dumps(prepare(args.source,args.model_root,args.output),indent=2))
