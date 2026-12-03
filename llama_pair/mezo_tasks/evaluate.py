"""Official candidate likelihood accuracy and greedy newline-terminated SQuAD F1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from llama_pair.model import SOURCES
from llama_pair.sweep import write_json
from raven_mezo.data import fingerprint,load_rows
from raven_mezo.estimators import seed_for
from .core import VERSION,qa_score,summarize
from .objective import TaskModel,batch


@torch.no_grad()
def generate(model,prompt_ids,seed,eos_id,newline_id,max_new_tokens=50,use_cache=True):
    device=next(model.parameters()).device;recurrent=model.family=='recurrent'
    raw=model.inner.raven if recurrent else model.inner
    if len(prompt_ids)+max_new_tokens>raw.config.max_position_embeddings:raise ValueError('Context overflow')
    ids=torch.tensor([prompt_ids],device=device);cache=None;s0=None;generated=[]
    if recurrent:
        dummy=torch.zeros((1,len(prompt_ids)+max_new_tokens,raw.config.n_embd),device=device)
        s0=model.inner.initial_state(dummy,[seed])
    reason='max_new_tokens'
    for _ in range(max_new_tokens):
        start=0 if cache is None else ids.shape[1]-1
        positions=torch.arange(start,ids.shape[1],device=device).unsqueeze(0)
        kw=dict(input_ids=ids[:,start:],position_ids=positions,past_key_values=cache,use_cache=use_cache)
        if recurrent:
            kw.update(input_states=s0[:,start:ids.shape[1]],num_steps=(4,0),
                      output_details={'return_logits':True,'return_latents':False,'return_head':False,'return_stats':False})
        else:kw['logits_to_keep']=1
        out=raw(**kw);token=int(out.logits[0,-1].argmax());generated.append(token)
        if token in (eos_id,newline_id):reason='eos' if token==eos_id else 'newline';break
        ids=torch.cat((ids,torch.tensor([[token]],device=device)),dim=1)
        cache=out.past_key_values if use_cache else None
    return generated,reason


def collect(root):
    root=Path(root);first=json.loads((root/'config_rank0.json').read_text());records=[]
    for rank in range(first['world_size']):
        cfg=json.loads((root/f'config_rank{rank}.json').read_text())
        if {k:v for k,v in cfg.items() if k!='rank'}!={k:v for k,v in first.items() if k!='rank'}:
            raise ValueError('Evaluation config mismatch')
        if not (root/f'complete_rank{rank}.json').exists():raise ValueError('Incomplete evaluation')
        records.extend(load_rows(root/f'predictions_rank{rank}.jsonl'))
    if len(records)!=first['examples'] or len({r['id'] for r in records})!=len(records):raise ValueError('Duplicate/missing examples')
    result=dict(**summarize(first['task'],records),complete=True,config=first)
    write_json(root/'summary.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['sst2','squad'])
    p.add_argument('--family',choices=['dense','recurrent']);p.add_argument('--model-dir')
    p.add_argument('--data-dir',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--split',choices=['dev','test','both'],default='both')
    p.add_argument('--collect',type=Path);a=p.parse_args()
    if a.collect:print(json.dumps(collect(a.collect)));return
    if not all([a.task,a.family,a.model_dir,a.data_dir,a.output]):raise ValueError('Missing arguments')
    rank,world,local=(int(os.environ.get(k,d)) for k,d in [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')])
    device=torch.device(f'cuda:{local}');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    manifest=json.loads((a.data_dir/'manifest.json').read_text());data_hash=fingerprint(a.data_dir)
    if manifest['version']!=VERSION or manifest['task']!=a.task:raise ValueError('Wrong data task/version')
    model=TaskModel.load(a.family,a.model_dir)
    source={k:v for k,v in SOURCES[a.family].items() if k!='files'}
    checkpoint='released_original'
    if a.checkpoint:
        marker=json.loads((a.checkpoint/'complete.json').read_text())
        saved=torch.load(a.checkpoint/'model.pt',map_location='cpu',weights_only=False);cfg=saved['config']
        if cfg['source']!=source or cfg['task']!=a.task or cfg['data_sha256']!=data_hash or saved['completed_steps']!=marker['completed_steps']:
            raise ValueError('Checkpoint task/model/data/step mismatch')
        model.load_state_dict(saved['model']);checkpoint=str(a.checkpoint.resolve());del saved
    model=model.to(device).eval();tokenizer=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True)
    for split in ['dev','test'] if a.split=='both' else [a.split]:
        root=a.output/split;root.mkdir(parents=True,exist_ok=True);rows=load_rows(a.data_dir/f'{split}.jsonl')
        cfg=dict(task=a.task,family=a.family,split=split,rank=rank,world_size=world,examples=len(rows),
                 data_sha256=data_hash,source=source,checkpoint=checkpoint,state_seed=98412,
                 task_version=VERSION,precision='fp32_tf32_off',max_new_tokens=50,
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        cp=root/f'config_rank{rank}.json'
        if cp.exists() and json.loads(cp.read_text())!=cfg:raise ValueError('Resume evaluation config changed')
        write_json(cp,cfg);path=root/f'predictions_rank{rank}.jsonl'
        records=load_rows(path) if path.exists() else [];seen={r['id'] for r in records}
        assigned=rows[rank::world]
        if len(seen)!=len(records) or not seen.issubset({r['id'] for r in assigned}):raise ValueError('Resume IDs changed')
        started=time.monotonic()
        for row in assigned:
            if row['id'] in seen:continue
            with torch.no_grad():
                if a.task=='sst2':
                    b,_=batch(a.task,row,device,manifest['pad_id'],98412);b.pop('target')
                    scores=model(**b,scores_only=True).float().cpu()[0].tolist()
                    predicted=max(range(2),key=lambda i:scores[i])
                    result=dict(id=row['id'],label=row['label'],predicted=predicted,scores=scores,
                                accuracy=float(predicted==row['label']))
                else:
                    tokens,reason=generate(model,row['prompt_ids'],seed_for(98412,0,row['id']),manifest['eos_id'],manifest['newline_id'])
                    text=tokenizer.decode(tokens,skip_special_tokens=True)
                    result=dict(id=row['id'],output=text,answers=row['answers'],generated_tokens=len(tokens),
                                stop_reason=reason,**qa_score(text,row['answers']))
            with path.open('a') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
            records.append(result)
            summary=dict(**summarize(a.task,records),assigned=len(assigned),seconds=time.monotonic()-started)
            write_json(root/f'summary_rank{rank}.json',summary)
            if len(records)%32==0 or len(records)==len(assigned):print(json.dumps(summary),flush=True)
        write_json(root/f'complete_rank{rank}.json',dict(examples=len(records)))
        if world==1:collect(root)


if __name__=='__main__':main()
