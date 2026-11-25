"""Short real-weight GPU checks, independent of the formal run directories."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from .data import collate, fingerprint, indices_for_step, load_rows
from .estimators import directions, mezo_sgd_update, train_batch
from .evaluate import evaluate, generate_one
from .model import FourLoopRaven, MODEL_ID, REVISION
from .train import lr_at


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('full', 'truncated', 'mezo', 'hybrid'), required=True)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=3)
    args = p.parse_args()
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group('nccl')
    torch.manual_seed(42)
    root = Path(args.data_dir)
    meta = json.loads((root/'manifest.json').read_text())
    rows, dev = load_rows(root/'train.jsonl'), load_rows(root/'dev.jsonl')[:8]
    total_steps = math.ceil(3*len(rows)/16)
    model = FourLoopRaven.load(args.model_dir).to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-5) if args.mode != 'mezo' else None
    baseline, _ = evaluate(model, dev, meta['pad_id'], meta['eos_id'])
    records = []
    # Exercise the longest actual training sequence before timing normal batches.
    longest = max(rows, key=lambda row: len(row['ids']))
    torch.cuda.reset_peak_memory_stats()
    worst_batch = collate([longest], device, meta['pad_id'], 23817)
    worst_info = train_batch(model, [worst_batch], args.mode, 0, 12345)
    worst_peak = torch.cuda.max_memory_allocated()
    worst_free, _ = torch.cuda.mem_get_info()
    if worst_free < 1024**3:
        raise RuntimeError('Less than 1 GiB free after longest-sequence check')
    model.zero_grad(set_to_none=True)
    del worst_batch
    gc.collect()
    # Restore the released checkpoint, including tiny FP32 perturbation rounding changes.
    from safetensors.torch import load_file
    model.raven.load_state_dict(load_file(str(Path(args.model_dir)/'model.safetensors')))
    for step in range(args.steps):
        ids = indices_for_step(len(rows), 16, 42, step)[rank::world]
        batches = [collate([rows[i]], device, meta['pad_id'], 23817, step) for i in ids]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        info = train_batch(model, batches, args.mode, step, 12345)
        lr = lr_at(step, total_steps, 1e-5, 0.03)
        if args.mode == 'mezo':
            params = list(model.parameters())
            grad_norm = abs(info['zo_coefficient'])*math.sqrt(sum(float(z.square().sum()) for z in directions(params, info['zo_direction_seed'])))
            mezo_sgd_update(model, info, lr)
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True))
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.step()
        if not math.isfinite(grad_norm):
            raise FloatingPointError('Non-finite gradient')
        torch.cuda.synchronize()
        records.append(dict(step=step+1, lr=lr, grad_norm=grad_norm,
                            seconds=time.perf_counter()-started,
                            peak_memory_bytes=torch.cuda.max_memory_allocated(), **info))
        if rank == 0:
            print(json.dumps(records[-1]), flush=True)
    after, _ = evaluate(model, dev, meta['pad_id'], meta['eos_id'])
    model.zero_grad(set_to_none=True)
    # Check the real checkpoint's cache path, not just the reduced-width test model.
    cached = generate_one(model, dev[rank % len(dev)]['prompt_ids'], 9912, meta['eos_id'], 8, use_cache=True)
    uncached = generate_one(model, dev[rank % len(dev)]['prompt_ids'], 9912, meta['eos_id'], 8, use_cache=False)
    if cached != uncached:
        raise AssertionError('Cached and uncached generation disagree')
    result = dict(mode=args.mode, rank=rank, world_size=world,
                  model=MODEL_ID, revision=REVISION, data_sha256=fingerprint(root),
                  torch=torch.__version__, baseline=baseline, after=after,
                  longest_input=len(longest['ids']), worst_peak_memory_bytes=worst_peak,
                  worst_free_memory_bytes=worst_free,
                  worst_info=worst_info, records=records, cache_check='passed',
                  parameters=sum(p.numel() for p in model.parameters()))
    results = [result]
    if world > 1:
        results = [None]*world
        dist.all_gather_object(results, result)
    if rank == 0:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(status='passed', ranks=results), indent=2)+'\n')
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
