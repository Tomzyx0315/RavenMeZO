"""Offline exact-gradient and recurrence diagnostics; never changes model parameters."""
import argparse
import json
from pathlib import Path

import torch

from .data import collate, load_rows
from .model import FourLoopRaven, loss_sum


def flatten_grad(loss, params, retain_graph=False):
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten().detach().cpu()
                      for p, g in zip(params, grads, strict=True)])


def diagnose(model, batch):
    shared = model.shared_parameters()
    e, freqs = model.prelude(batch['ids'])
    states = [model.initial_state(e, batch['seeds'], batch['lengths'])]
    for i in range(4):
        states.append(model.loop(e, states[-1], freqs, i))
    mask = torch.arange(e.shape[1], device=e.device)[None, :] < torch.tensor(batch['lengths'], device=e.device)[:, None]
    loss = loss_sum(model.coda(states[-1], freqs), batch['labels']) / (batch['labels'] != -100).sum()
    state_vjps = torch.autograd.grad(loss, states[1:], retain_graph=True)
    full = flatten_grad(loss, shared, retain_graph=True)
    early_loss = (states[3] * state_vjps[2].detach()).sum()
    early = flatten_grad(early_loss, shared)
    truncated_logits = model(batch['ids'], batch['seeds'], batch['lengths'], truncated=True)
    truncated_loss = loss_sum(truncated_logits, batch['labels']) / (batch['labels'] != -100).sum()
    last = flatten_grad(truncated_loss, shared)
    cosine = torch.dot(early, last) / (early.norm() * last.norm()).clamp_min(1e-30)
    return dict(loss=float(loss.detach()), shared_parameters=full.numel(),
                full_shared_norm=float(full.norm()), early_three_norm=float(early.norm()),
                last_loop_norm=float(last.norm()), early_to_last_norm=float(early.norm()/last.norm().clamp_min(1e-30)),
                early_last_cosine=float(cosine),
                decomposition_relative_error=float((full-early-last).norm()/full.norm().clamp_min(1e-30)),
                state_change_relative=[float((states[i][mask]-states[i-1][mask]).norm()/states[i][mask].norm().clamp_min(1e-30)) for i in range(1,5)],
                state_vjp_norms=[float(g[mask].norm()) for g in state_vjps],
                note='State convergence does not imply early parameter-gradient contributions vanish.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir')
    p.add_argument('--checkpoint')
    p.add_argument('--data-dir', default='data/gsm8k')
    p.add_argument('--device', default='cuda')
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    model = FourLoopRaven.load(args.model_dir)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=False)['model'])
    model.to(args.device).eval()
    root = Path(args.data_dir)
    meta = json.loads((root/'manifest.json').read_text())
    rows = load_rows(root/'dev.jsonl')[:args.samples]
    results = [dict(id=row['id'], **diagnose(model, collate([row], args.device, meta['pad_id'], 98412))) for row in rows]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
