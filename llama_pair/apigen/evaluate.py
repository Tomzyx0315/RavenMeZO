"""Unconstrained greedy calls from released or validated fine-tuned Llama checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from raven_mezo.estimators import seed_for
from raven_mezo.data import fingerprint
from llama_pair.model import PairModel, SOURCES
from .core import VERSION, completed_response, score, summarize


@torch.no_grad()
def generate(model, prompt_ids, seed, eos_id, tokenizer, max_new_tokens=512, use_cache=True):
    device = next(model.parameters()).device
    recurrent = model.family == 'recurrent'
    raw = model.inner.raven if recurrent else model.inner
    if len(prompt_ids)+max_new_tokens > raw.config.max_position_embeddings:
        raise ValueError('Prompt plus requested generation budget exceeds model context; do not silently truncate')
    ids = torch.tensor([prompt_ids], device=device)
    s0 = None
    if recurrent:
        dummy = torch.zeros((1,len(prompt_ids)+max_new_tokens,raw.config.n_embd),device=device)
        s0 = model.inner.initial_state(dummy,[seed])
    generated, cache, reason = [], None, 'max_new_tokens'
    for _ in range(max_new_tokens):
        begin = 0 if cache is None else ids.shape[1]-1
        positions = torch.arange(begin,ids.shape[1],device=device).unsqueeze(0)
        kwargs = dict(input_ids=ids[:,begin:], position_ids=positions,
                      past_key_values=cache,use_cache=use_cache)
        if recurrent:
            kwargs.update(input_states=s0[:,begin:ids.shape[1]],num_steps=(4,0),
                          output_details={'return_logits':True,'return_latents':False,
                                          'return_head':False,'return_stats':False})
        else:
            kwargs['logits_to_keep'] = 1
        out = raw(**kwargs)
        token = int(out.logits[0,-1].argmax())
        generated.append(token)
        if token == eos_id:
            reason = 'eos'
            break
        if completed_response(tokenizer.decode(generated,skip_special_tokens=True)):
            reason = 'complete_json'
            break
        ids = torch.cat((ids,torch.tensor([[token]],device=device)),dim=1)
        cache = out.past_key_values if use_cache else None
    return generated, reason


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    temp.replace(path)


def data_fingerprint(directory):
    h = hashlib.sha256()
    for name in ('manifest.json','dev.jsonl'):
        h.update((Path(directory)/name).read_bytes())
    return h.hexdigest()


def collect(output):
    root = Path(output)
    configs, records = [], []
    paths = sorted(root.glob('config_rank*.json'))
    if not paths:
        raise ValueError('No evaluation workers')
    first = json.loads(paths[0].read_text())
    for rank in range(first['world_size']):
        cfg = json.loads((root/f'config_rank{rank}.json').read_text())
        for key in ('family','data_sha256','max_new_tokens','state_seed','source','scoring','world_size','examples','limit','code_sha256','scorer_sha256','checkpoint'):
            if cfg[key] != first[key]:
                raise ValueError(f'Worker configuration mismatch: {key}')
        if not (root/f'complete_rank{rank}.json').exists():
            raise ValueError(f'Worker {rank} not complete')
        records.extend(json.loads(line) for line in (root/f'predictions_rank{rank}.jsonl').read_text().splitlines())
        configs.append(cfg)
    if len(records) != first['examples'] or len({r['id'] for r in records}) != len(records):
        raise ValueError('Incomplete or duplicate evaluation')
    result = dict(**summarize(records),complete=True,family=first['family'],source=first['source'],
                  scoring=VERSION,checkpoint=first['checkpoint'],zero_shot=True)
    atomic_json(root/'summary.json',result)
    return result


def load_finetuned(model, checkpoint, data, family):
    cp=Path(checkpoint)
    marker=json.loads((cp/'complete.json').read_text())
    saved=torch.load(cp/'model.pt',map_location='cpu',weights_only=False)
    cfg=saved['config']
    expected={k:v for k,v in SOURCES[family].items() if k!='files'}
    if cfg['family']!=family or cfg['source']!=expected or cfg['data_sha256']!=fingerprint(data):
        raise ValueError('Checkpoint model/data mismatch')
    if saved['completed_steps']!=marker['completed_steps']:
        raise ValueError('Checkpoint completion marker mismatch')
    model.load_state_dict(saved['model'],strict=True)
    return dict(path=str(cp),completed_steps=saved['completed_steps'],training_config=cfg)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',help='Complete fine-tuned checkpoint directory; omit for the released model')
    p.add_argument('--family',choices=['dense','recurrent'])
    p.add_argument('--model-dir')
    p.add_argument('--data-dir')
    p.add_argument('--output')
    p.add_argument('--rank',type=int,default=int(os.environ.get('RANK','0')))
    p.add_argument('--world-size',type=int,default=int(os.environ.get('WORLD_SIZE','1')))
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--max-new-tokens',type=int,default=512)
    p.add_argument('--state-seed',type=int,default=98412)
    p.add_argument('--collect')
    a=p.parse_args()
    if a.collect:
        print(json.dumps(collect(a.collect),indent=2));return
    if not all((a.family,a.model_dir,a.data_dir,a.output)) or not 0<=a.rank<a.world_size or a.limit<0 or a.max_new_tokens<=0:
        raise ValueError('Invalid evaluation configuration')
    root,data=Path(a.output),Path(a.data_dir)
    root.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data/'manifest.json').read_text())
    if manifest['scoring'] != VERSION:
        raise ValueError('Data/evaluator version mismatch')
    rows=[json.loads(line) for line in (data/'dev.jsonl').read_text().splitlines()]
    if a.limit: rows=rows[:a.limit]
    args_config=vars(a).copy();args_config.pop('checkpoint')
    cfg=dict(args_config,examples=len(rows),data_sha256=data_fingerprint(data),scoring=VERSION,
             source={k:v for k,v in SOURCES[a.family].items() if k!='files'},
             checkpoint=str(Path(a.checkpoint).resolve()) if a.checkpoint else 'released_initial',loops=4 if a.family=='recurrent' else 1,
             precision='FP32; TF32 disabled',decoding='greedy; no constrained decoding; no answer prefill',
             initial_state_policy='fixed per-example s0 allocated for full prompt plus generation budget',
             code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             scorer_sha256=hashlib.sha256(Path(__file__).with_name('core.py').read_bytes()).hexdigest())
    config_path=root/f'config_rank{a.rank}.json'
    if config_path.exists() and json.loads(config_path.read_text())!=cfg:
        raise ValueError('Refusing to mix evaluation configurations')
    atomic_json(config_path,cfg)
    path=root/f'predictions_rank{a.rank}.jsonl'
    predictions=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    seen={r['id'] for r in predictions}
    assigned=rows[a.rank::a.world_size]
    if len(seen)!=len(predictions) or not seen.issubset({r['id'] for r in assigned}):
        raise ValueError('Invalid resumed IDs')
    local=int(os.environ.get('LOCAL_RANK','0'))
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=PairModel.load(a.family,a.model_dir)
    if a.checkpoint:
        details=load_finetuned(model,a.checkpoint,data,a.family)
        atomic_json(root/f'checkpoint_rank{a.rank}.json',details)
    model.to(f'cuda:{local}').eval()
    tokenizer=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True)
    started=time.monotonic()
    for row in assigned:
        if row['id'] in seen:continue
        ids,reason=generate(model,row['prompt_ids'],seed_for(a.state_seed,0,row['id']),
                            manifest['eos_id'],tokenizer,a.max_new_tokens)
        text=tokenizer.decode(ids,skip_special_tokens=True)
        prediction=dict(id=row['id'],query=row['query'],output=text,reference=row['calls'],
                        score=score(text,row['calls'],row['tools']),reference_calls=len(row['calls']),
                        prompt_tokens=len(row['prompt_ids']),generated_tokens=len(ids),stop_reason=reason)
        with path.open('a') as f:
            f.write(json.dumps(prediction,ensure_ascii=False)+'\n');f.flush()
        predictions.append(prediction)
        summary=dict(**summarize(predictions),assigned=len(assigned),elapsed=time.monotonic()-started,
                     peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        atomic_json(root/f'summary_rank{a.rank}.json',summary)
        if len(predictions)%16==0 or len(predictions)==len(assigned):
            print(json.dumps(summary),flush=True)
    atomic_json(root/f'complete_rank{a.rank}.json',dict(examples=len(predictions)))
    if a.world_size==1:print(json.dumps(collect(root)),flush=True)


if __name__=='__main__':main()
