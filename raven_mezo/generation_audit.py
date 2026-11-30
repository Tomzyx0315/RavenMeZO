"""Paired short/long GSM8K decoding, with resumable per-example records."""
import argparse
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from .data import fingerprint, load_rows
from .estimators import seed_for
from .evaluate import number
from .model import FourLoopRaven, MODEL_ID, REVISION
from .rescore_completions import current_answer, NEXT_QUESTION


@torch.no_grad()
def generate(model, prompt_ids, seed, eos_id, tokenizer, max_new_tokens, use_cache=True):
    """Use one long trajectory for both budgets, so their initial states agree."""
    r = model.raven
    device = next(model.parameters()).device
    context = r.config.max_position_embeddings
    budget = min(max_new_tokens, context - len(prompt_ids))
    if budget <= 0:
        raise ValueError('Prompt fills the context window')
    ids = torch.tensor([prompt_ids], device=device)
    dummy = torch.zeros((1, len(prompt_ids) + budget, r.config.n_embd), device=device)
    s0 = model.initial_state(dummy, [seed])
    cache, generated = None, []
    reason = 'max_new_tokens' if budget == max_new_tokens else 'context_limit'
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
            reason = 'eos'
            break
        if NEXT_QUESTION.search(tokenizer.decode(generated, skip_special_tokens=True)):
            reason = 'next_question'
            break
        ids = torch.cat((ids, torch.tensor([[token]], device=device)), dim=1)
        cache = out.past_key_values if use_cache else None
    return generated, reason


def score(ids, tokenizer, reference, short_budget, reason):
    truth = number(reference, True)
    if truth is None:
        raise ValueError('Reference lacks a numeric #### answer')
    result = dict(reference=str(truth), generated_tokens=len(ids), stop_reason=reason,
                  continued_beyond_short=len(ids) > short_budget,
                  hit_long_limit=reason in ('max_new_tokens', 'context_limit'))
    for label, tokens in [('short', ids[:short_budget]), ('long', ids)]:
        raw = tokenizer.decode(tokens, skip_special_tokens=True)
        answer = current_answer(raw)
        prediction = number(answer)
        result[label] = dict(output=raw, answer_output=answer, prediction=str(prediction),
                             correct=prediction == truth, has_final_marker='####' in answer)
    return result


def summarize(predictions):
    n = len(predictions)
    return dict(generated=n,
                short_correct=sum(p['short']['correct'] for p in predictions),
                long_correct=sum(p['long']['correct'] for p in predictions),
                short_accuracy=sum(p['short']['correct'] for p in predictions)/n if n else None,
                long_accuracy=sum(p['long']['correct'] for p in predictions)/n if n else None,
                continued_beyond_short=sum(p['continued_beyond_short'] for p in predictions),
                hit_long_limit=sum(p['hit_long_limit'] for p in predictions),
                short_wrong_long_correct=sum(not p['short']['correct'] and p['long']['correct'] for p in predictions),
                short_correct_long_wrong=sum(p['short']['correct'] and not p['long']['correct'] for p in predictions),
                stop_reasons={r: sum(p['stop_reason'] == r for p in predictions)
                              for r in ('eos', 'next_question', 'max_new_tokens', 'context_limit')})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint')
    p.add_argument('--model-dir', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--split', choices=('dev', 'test'), default='dev')
    p.add_argument('--short-budget', type=int, default=256)
    p.add_argument('--max-new-tokens', type=int, default=1024)
    p.add_argument('--state-seed', type=int, default=98412)
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    if not 0 < args.short_budget <= args.max_new_tokens or args.limit < 0:
        raise ValueError('Invalid budgets or example limit')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), revision=REVISION, model_id=MODEL_ID, loops=4,
                  data_sha256=fingerprint(Path(args.data_dir)), scoring='next_question_v1',
                  initial_state_policy='one_long_trajectory_shared_across_budgets')
    path = root / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Refusing to resume a different evaluation configuration')
    path.write_text(json.dumps(config, indent=2) + '\n')
    predictions_path = root / 'predictions.jsonl'
    predictions = [json.loads(line) for line in predictions_path.read_text().splitlines()] if predictions_path.exists() else []
    seen = {r['id'] for r in predictions}
    if len(seen) != len(predictions):
        raise ValueError('Duplicate example IDs in prior evaluation output')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = FourLoopRaven.load(args.model_dir)
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'], strict=True)
        del saved
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, revision=REVISION)
    data = Path(args.data_dir)
    manifest = json.loads((data/'manifest.json').read_text())
    rows = load_rows(data / f'{args.split}.jsonl')
    if args.limit:
        rows = rows[:args.limit]
    if not seen.issubset({r['id'] for r in rows}):
        raise ValueError('Prior output contains IDs outside this evaluation')
    started = time.monotonic()
    for row in rows:
        if row['id'] in seen:
            continue
        ids, reason = generate(model, row['prompt_ids'], seed_for(args.state_seed, 0, row['id']),
                               manifest['eos_id'], tokenizer, args.max_new_tokens)
        prediction = dict(id=row['id'], **score(ids, tokenizer, row['answer'], args.short_budget, reason))
        with predictions_path.open('a') as f:
            f.write(json.dumps(prediction) + '\n')
            f.flush()
        predictions.append(prediction)
        summary = dict(label=args.label, **summarize(predictions), total=len(rows),
                       complete=len(predictions) == len(rows), elapsed_this_session=time.monotonic()-started)
        temp = root / 'summary.tmp'
        temp.write_text(json.dumps(summary, indent=2) + '\n')
        temp.replace(root / 'summary.json')
        if len(predictions) % 16 == 0 or len(predictions) == len(rows):
            print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
