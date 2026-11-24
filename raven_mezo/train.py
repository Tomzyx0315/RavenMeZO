import argparse
import json
import math
import os
from pathlib import Path
import signal
import time

import torch
import torch.distributed as dist

from .data import collate, fingerprint, indices_for_step, load_rows
from .estimators import directions, mezo_sgd_update, sum_across_ranks, train_batch
from .evaluate import evaluate
from .model import FourLoopRaven, MODEL_ID, REVISION


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('mezo', 'truncated', 'full', 'hybrid'), required=True)
    p.add_argument('--model-dir')
    p.add_argument('--data-dir', default='data/gsm8k')
    p.add_argument('--output', required=True)
    p.add_argument('--resume')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=16, help='Global optimizer batch, all ranks combined')
    p.add_argument('--micro-batch-size', type=int, default=1)
    p.add_argument('--epochs', type=float, default=3)
    p.add_argument('--steps', type=int, default=0, help='Override epoch-derived step count')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--optimizer', choices=('sgd', 'adamw'), default='sgd')
    p.add_argument('--weight-decay', type=float, default=0)
    p.add_argument('--warmup-fraction', type=float, default=0.03)
    p.add_argument('--clip', type=float, default=0, help='0 disables clipping, for every method')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--state-seed', type=int, default=23817)
    p.add_argument('--zo-seed', type=int, default=12345)
    p.add_argument('--epsilon', type=float, default=1e-3)
    p.add_argument('--zo-lambda', type=float, default=1.0)
    p.add_argument('--norm-ratio', type=float, default=None)
    p.add_argument('--eval-every', type=int, default=200)
    p.add_argument('--generation-samples', type=int, default=64, help='Fixed dev subset; final test evaluated separately')
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--save-every', type=int, default=200)
    p.add_argument('--keep-checkpoints', type=int, default=2)
    return p.parse_args()


def lr_at(step, steps, base, warmup_fraction):
    warmup = int(steps * warmup_fraction)
    if step < warmup:
        return base * (step + 1) / warmup
    return base * max(0, (steps - step) / max(1, steps - warmup))


def save_checkpoint(root, model, optimizer, config, completed, keep):
    path = root / f'step_{completed:06d}.pt'
    temp = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict() if optimizer else None,
                    config=config, completed_steps=completed), temp)
    temp.replace(path)
    (root / 'latest.txt').write_text(path.name + '\n')
    for old in sorted(root.glob('step_*.pt'))[:-keep]:
        old.unlink()


def main():
    from transformers import AutoTokenizer
    args = parse_args()
    if args.mode == 'mezo' and args.optimizer != 'sgd':
        raise ValueError('The MeZO arm is seed-replayed SGD; use --optimizer sgd')
    if args.batch_size < 1 or args.micro_batch_size < 1 or args.keep_checkpoints < 1:
        raise ValueError('Batch sizes and checkpoint retention must be positive')
    if args.lr <= 0 or not math.isfinite(args.lr) or not 0 <= args.warmup_fraction < 1 or args.clip < 0:
        raise ValueError('Invalid learning rate, warmup fraction, or clipping threshold')
    if args.epochs <= 0 or args.steps < 0 or args.eval_every < 0 or args.save_every < 0:
        raise ValueError('Invalid training/evaluation interval')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    device = torch.device(f'cuda:{local_rank}' if args.device == 'cuda' else args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        # Finite-difference reference run: avoid TF32 changing small differences.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    if args.batch_size % (world * args.micro_batch_size):
        raise ValueError('global batch must be divisible by world_size * micro_batch_size')
    root = Path(args.output)
    output_error = [None]
    if rank == 0 and root.exists() and any(root.iterdir()) and not args.resume:
        output_error[0] = 'Output is nonempty; pass --resume or use a fresh run directory'
    if dist.is_initialized():
        dist.broadcast_object_list(output_error, src=0)
    if output_error[0]:
        raise ValueError(output_error[0])
    root.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_dir)
    manifest = json.loads((data / 'manifest.json').read_text())
    train_rows, dev_rows = load_rows(data / 'train.jsonl'), load_rows(data / 'dev.jsonl')
    if not train_rows or not dev_rows:
        raise ValueError('Need nonempty training and development splits')
    total_steps = args.steps or math.ceil(args.epochs * len(train_rows) / args.batch_size)
    config = dict(vars(args), total_steps=total_steps, model_id=MODEL_ID, revision=REVISION,
                  loops=4, data_sha256=fingerprint(data), world_size=world,
                  dtype='float32', intermediate_supervision=False,
                  prelude_zo=False, direction_scope='global_optimizer_batch')
    torch.manual_seed(args.seed)
    model = FourLoopRaven.load(args.model_dir).to(device)
    model.train()
    optimizer = None
    if args.mode != 'mezo':
        optimizer_cls = torch.optim.SGD if args.optimizer == 'sgd' else torch.optim.AdamW
        optimizer = optimizer_cls(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    completed = 0
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        ignored = {'resume', 'output', 'model_dir', 'data_dir', 'device', 'world_size',
                   'eval_every', 'save_every', 'keep_checkpoints'}
        differences = {k for k, v in config.items() if k not in ignored and saved['config'].get(k) != v}
        if differences:
            raise ValueError(f'Resume configuration changed: {sorted(differences)}')
        model.load_state_dict(saved['model'], strict=True)
        if optimizer:
            optimizer.load_state_dict(saved['optimizer'])
        completed = saved['completed_steps']
        del saved
    if rank == 0:
        (root / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir or MODEL_ID, revision=REVISION) if args.generation_samples else None
    stop = [False]
    def request_stop(*_):
        stop[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def record(record):
        if rank == 0:
            with (root / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record, allow_nan=False) + '\n')
            print(json.dumps(record, allow_nan=False), flush=True)

    def validation(step):
        metrics, predictions = evaluate(model, dev_rows, manifest['pad_id'], manifest['eos_id'],
                                         tokenizer, args.generation_samples, args.max_new_tokens)
        record(dict(event='eval', step=step, **metrics))
        if rank == 0 and predictions:
            (root / f'dev_predictions_{step:06d}.json').write_text(json.dumps(predictions, indent=2) + '\n')

    if args.eval_every and completed == 0:
        validation(0)
    params = list(model.parameters())
    for step in range(completed, total_steps):
        if device.type == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        indices = indices_for_step(len(train_rows), args.batch_size, args.seed, step)[rank::world]
        batches = [collate([train_rows[j] for j in indices[i:i+args.micro_batch_size]],
                           device, manifest['pad_id'], args.state_seed, step)
                   for i in range(0, len(indices), args.micro_batch_size)]
        metrics = train_batch(model, batches, args.mode, step, args.zo_seed, args.epsilon,
                              args.zo_lambda, args.norm_ratio)
        lr = lr_at(step, total_steps, args.lr, args.warmup_fraction)
        if args.mode == 'mezo':
            grad_norm = abs(metrics['zo_coefficient']) * math.sqrt(sum(
                float(z.square().sum()) for z in directions(params, metrics['zo_direction_seed'])))
            if not math.isfinite(grad_norm):
                raise FloatingPointError('Non-finite MeZO gradient norm')
            update_info = dict(metrics)
            if args.clip and grad_norm > args.clip:
                update_info['zo_coefficient'] *= args.clip / grad_norm
            mezo_sgd_update(model, update_info, lr, args.weight_decay)
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.clip or float('inf'),
                                                              error_if_nonfinite=True))
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.step()
        completed = step + 1
        if device.type == 'cuda':
            torch.cuda.synchronize()
        record(dict(event='train', step=completed, lr=lr, grad_norm=grad_norm,
                    seconds=time.perf_counter()-started,
                    peak_memory_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None,
                    **metrics))
        stop_tensor = torch.tensor(int(stop[0]), device=device)
        sum_across_ranks(stop_tensor)
        stopping = bool(stop_tensor)
        if args.eval_every and not stopping and (completed % args.eval_every == 0 or completed == total_steps):
            validation(completed)
        if stopping or completed == total_steps or (args.save_every and completed % args.save_every == 0):
            if rank == 0:
                save_checkpoint(root, model, optimizer, config, completed, args.keep_checkpoints)
            if dist.is_initialized():
                dist.barrier()
        if stopping:
            record(dict(event='paused', step=completed))
            break
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
