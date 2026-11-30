"""Audit stored outputs with a reference-independent next-question boundary."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

NEXT_QUESTION = re.compile(r'(?im)^[ \t]*(?:#{1,6}[ \t]*)?Question[ \t]*:')


def current_answer(text):
    match = NEXT_QUESTION.search(text)
    return text[:match.start()].rstrip() if match else text


def extract_number(text):
    if '####' in text:
        text = text.rsplit('####', 1)[1]
    values = re.findall(r'-?\d[\d,]*(?:\.\d+)?', text)
    return Decimal(values[-1].replace(',', '')) if values else None


def rescore(rows):
    predictions = []
    for row in rows:
        text = current_answer(row['output'])
        prediction = extract_number(text)
        predictions.append(dict(row, stopped_output=text, stopped_prediction=str(prediction),
                                stopped_correct=prediction==Decimal(row['reference']),
                                next_question_found=bool(NEXT_QUESTION.search(row['output']))))
    return dict(count=len(rows), original_correct=sum(r['correct'] for r in rows),
                stopped_correct=sum(r['stopped_correct'] for r in predictions),
                next_question_count=sum(r['next_question_found'] for r in predictions),
                fixed=sum(not r['correct'] and r['stopped_correct'] for r in predictions),
                lost=sum(r['correct'] and not r['stopped_correct'] for r in predictions),
                predictions=predictions)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-root', required=True)
    p.add_argument('--output', required=True)
    args=p.parse_args()
    root=Path(args.run_root)
    result={'rule':NEXT_QUESTION.pattern,
            'note':'Same stored generations, unchanged prompts/checkpoints/seeds; score only text before first next-question header. No reference-dependent boundary.',
            'runs':{}}
    for mode in ['full','truncated','mezo','hybrid']:
        result['runs'][mode]={}
        for path in sorted((root/f'gsm8k_{mode}_seed42').glob('dev_predictions_*.json')):
            step=int(path.stem.rsplit('_',1)[1])
            result['runs'][mode][step]=rescore(json.loads(path.read_text()))
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({m:{s:{k:v for k,v in r.items() if k!='predictions'} for s,r in runs.items()}
                      for m,runs in result['runs'].items()},indent=2))


if __name__=='__main__':
    main()
