import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re

import torch
import torch.distributed as dist

from .data import collate, load_rows
from .estimators import seed_for, sum_across_ranks
from .model import FourLoopRaven, MODEL_ID, REVISION, loss_sum
from .rescore_completions import current_answer, NEXT_QUESTION


def number(text, require_marker=False):
    if '####' in text:
        text = text.rsplit('####', 1)[1]
    elif require_marker:
        return None
    matches = re.findall(r'-?\d[\d,]*(?:\.\d+)?', text)
    if not matches:
        return None
    try:
        return Decimal(matches[-1].replace(',', ''))
    except InvalidOperation:
        return None


@torch.no_grad()
def generate_one(model, prompt_ids, seed, eos_id, max_new_tokens=256, use_cache=True):
    """Greedy decoding with fixed four loops and a reproducible random state per token.

    Use the upstream forward/cache directly; its inherited generation helpers include
    unrelated Huginn paths that were not tested by the Raven authors.
    """
    r = model.raven
    device = next(model.parameters()).device
    context = r.config.max_position_embeddings
    if len(prompt_ids) >= context:
        raise ValueError('Prompt fills the context window')
    budget = min(max_new_tokens, context - len(prompt_ids))
    ids = torch.tensor([prompt_ids], device=device)
    dummy = torch.zeros((1, len(prompt_ids) + budget, r.config.n_embd), device=device)
    s0 = model.initial_state(dummy, [seed])
    cache = None
    generated = []
    for _ in range(budget):
        begin = 0 if cache is None else ids.shape[1] - 1
        positions = torch.arange(begin, ids.shape[1], device=device)
        out = r(ids[:, begin:], input_states=s0[:, begin:ids.shape[1]],
                position_ids=positions.unsqueeze(0), num_steps=(4, 0),
                past_key_values=cache, use_cache=use_cache,
                output_details={'return_logits': True, 'return_latents': False,
                                'return_head': False, 'return_stats': False})
        token = int(out.logits[0, -1].argmax())
        generated.append(token)
        if token == eos_id:
            break
        ids = torch.cat((ids, torch.tensor([[token]], device=device)), dim=1)
        cache = out.past_key_values if use_cache else None
    return generated


@torch.no_grad()
def evaluate(model, rows, pad_id, eos_id, tokenizer=None, generation_samples=0,
             max_new_tokens=256, state_seed=98412):
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    predictions = []
    for i in range(rank, len(rows), world):
        row = rows[i]
        b = collate([row], device, pad_id, state_seed)
        tokens = int((b['labels'] != -100).sum())
        if tokens:
            logits = model(b['ids'], b['seeds'], b['lengths'])
            totals[0] += loss_sum(logits, b['labels']).double()
            totals[1] += tokens
        if i < generation_samples:
            ids = generate_one(model, row['prompt_ids'], seed_for(state_seed, 0, row['id']),
                               eos_id, max_new_tokens)
            text = tokenizer.decode(ids, skip_special_tokens=True)
            answer_text = current_answer(text)
            truth, prediction = number(row['answer'], True), number(answer_text)
            if truth is None:
                raise ValueError('GSM8K reference lacks a numeric #### answer')
            correct = prediction == truth
            totals[2] += correct
            totals[3] += 1
            predictions.append(dict(id=row['id'], output=text, correct=correct,
                                    prediction=str(prediction), reference=str(truth),
                                    answer_output=answer_text,
                                    stopped_at_next_question=bool(NEXT_QUESTION.search(text)),
                                    scoring='next_question_v1'))
    sum_across_ranks(totals)
    if dist.is_initialized():
        gathered = [None] * world
        dist.all_gather_object(gathered, predictions)
        predictions = [p for group in gathered for p in group]
    model.train(was_training)
    return dict(loss=float(totals[0] / totals[1]) if totals[1] else None,
                accuracy=float(totals[2] / totals[3]) if totals[3] else None,
                generated=int(totals[3]), target_tokens=int(totals[1]),
                scoring='next_question_v1'), sorted(predictions, key=lambda p: p['id'])


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--model-dir')
    p.add_argument('--data-dir', default='data/gsm8k')
    p.add_argument('--split', choices=('dev', 'test'), default='test')
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    model = FourLoopRaven.load(args.model_dir)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    model.to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir or MODEL_ID, revision=REVISION)
    root = Path(args.data_dir)
    manifest = json.loads((root / 'manifest.json').read_text())
    rows = load_rows(root / f'{args.split}.jsonl')
    metrics, predictions = evaluate(model, rows, manifest['pad_id'], manifest['eos_id'],
                                    tokenizer, len(rows), args.max_new_tokens)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(checkpoint=args.checkpoint, split=args.split,
                                   metrics=metrics, predictions=predictions), indent=2) + '\n')
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
