"""Independent generation workers; no FSDP collectives inside variable-length decoding."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from raven_mezo.data import fingerprint, load_rows
from raven_mezo.estimators import seed_for
from raven_mezo.generation_audit import generate as generate_recurrent, score, summarize
from raven_mezo.rescore_completions import NEXT_QUESTION
from .model import PairModel, SOURCES


@torch.no_grad()
def generate(model,prompt_ids,seed,eos_id,tokenizer,max_new_tokens=1024,use_cache=True):
    if model.family=='recurrent':
        return generate_recurrent(model.inner,prompt_ids,seed,eos_id,tokenizer,max_new_tokens,use_cache)
    r=model.inner
    device=next(model.parameters()).device
    budget=min(max_new_tokens,r.config.max_position_embeddings-len(prompt_ids))
    if budget<=0:
        raise ValueError('Prompt fills context')
    ids=torch.tensor([prompt_ids],device=device)
    cache,generated=None,[]
    reason='max_new_tokens' if budget==max_new_tokens else 'context_limit'
    for _ in range(budget):
        begin=0 if cache is None else ids.shape[1]-1
        positions=torch.arange(begin,ids.shape[1],device=device)
        out=r(input_ids=ids[:,begin:],position_ids=positions.unsqueeze(0),
              past_key_values=cache,use_cache=use_cache,logits_to_keep=1)
        token=int(out.logits[0,-1].argmax())
        generated.append(token)
        if token==eos_id:
            reason='eos'
            break
        if NEXT_QUESTION.search(tokenizer.decode(generated,skip_special_tokens=True)):
            reason='next_question'
            break
        ids=torch.cat((ids,torch.tensor([[token]],device=device)),dim=1)
        cache=out.past_key_values if use_cache else None
    return generated,reason


def collect(root):
    root=Path(root)
    config=json.loads((root/'config.json').read_text())
    rows=[]
    for rank in range(config['world_size']):
        if not (root/f'complete_rank{rank}.json').exists():
            raise ValueError(f'Worker {rank} not complete')
        rows.extend(json.loads(line) for line in (root/f'predictions_rank{rank}.jsonl').read_text().splitlines())
    if len({r['id'] for r in rows})!=len(rows) or len(rows)!=config['examples']:
        raise ValueError('Incomplete or duplicate evaluation examples')
    result=dict(**summarize(rows),complete=True,family=config['family'],checkpoint=config['checkpoint'],
                short_budget=config['short_budget'],long_budget=config['max_new_tokens'])
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--family',choices=('dense','recurrent'))
    p.add_argument('--model-dir')
    p.add_argument('--data-dir')
    p.add_argument('--output')
    p.add_argument('--checkpoint',help='Checkpoint directory containing model.pt and complete.json')
    p.add_argument('--split',choices=('dev','test'),default='dev')
    p.add_argument('--short-budget',type=int,default=256)
    p.add_argument('--max-new-tokens',type=int,default=1024)
    p.add_argument('--state-seed',type=int,default=98412)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--collect')
    args=p.parse_args()
    if args.collect:
        collect(args.collect)
        return
    if not all([args.family,args.model_dir,args.data_dir,args.output]) or not 0<args.short_budget<=args.max_new_tokens or args.limit<0:
        raise ValueError('Missing evaluation paths or invalid budgets')
    rank,world,local=(int(os.environ.get(k,d)) for k,d in [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')])
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    data=Path(args.data_dir)
    manifest=json.loads((data/'manifest.json').read_text())
    rows=load_rows(data/f'{args.split}.jsonl')
    if args.limit:
        rows=rows[:args.limit]
    config=dict(vars(args),world_size=world,examples=len(rows),data_sha256=fingerprint(data),
                source={k:v for k,v in SOURCES[args.family].items() if k!='files'},scoring='next_question_v1',
                loops=4 if args.family=='recurrent' else 1,
                initial_state_policy='one_long_trajectory_shared_across_budgets' if args.family=='recurrent' else 'none')
    cfg=root/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        raise ValueError('Evaluation configuration changed')
    temp=root/f'config_rank{rank}.tmp'
    temp.write_text(json.dumps(config,indent=2)+'\n')
    temp.replace(cfg)
    path=root/f'predictions_rank{rank}.jsonl'
    predictions=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    seen={r['id'] for r in predictions}
    assigned=rows[rank::world]
    if len(seen)!=len(predictions) or not seen.issubset({r['id'] for r in assigned}):
        raise ValueError('Invalid resumed evaluation IDs')
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=PairModel.load(args.family,args.model_dir)
    if args.checkpoint:
        cp=Path(args.checkpoint)
        if not (cp/'complete.json').exists():
            raise ValueError('Incomplete checkpoint')
        saved=torch.load(cp/'model.pt',map_location='cpu',weights_only=False)
        if saved['config']['family']!=args.family or saved['config']['data_sha256']!=fingerprint(data):
            raise ValueError('Checkpoint/data mismatch')
        model.load_state_dict(saved['model'],strict=True)
        del saved
    model.to(f'cuda:{local}').eval()
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    started=time.monotonic()
    for row in assigned:
        if row['id'] in seen:
            continue
        ids,reason=generate(model,row['prompt_ids'],seed_for(args.state_seed,0,row['id']),
                            manifest['eos_id'],tokenizer,args.max_new_tokens)
        pred=dict(id=row['id'],**score(ids,tokenizer,row['answer'],args.short_budget,reason))
        with path.open('a') as f:
            f.write(json.dumps(pred)+'\n')
            f.flush()
        predictions.append(pred)
        result=dict(rank=rank,**summarize(predictions),assigned_examples=len(assigned),elapsed=time.monotonic()-started)
        temp=root/f'summary_rank{rank}.tmp'
        temp.write_text(json.dumps(result,indent=2)+'\n')
        temp.replace(root/f'summary_rank{rank}.json')
        if len(predictions)%16==0:
            print(json.dumps(result),flush=True)
    (root/f'complete_rank{rank}.json').write_text(json.dumps(dict(examples=len(predictions)))+'\n')
    if world==1:
        collect(root)


if __name__=='__main__':
    main()
