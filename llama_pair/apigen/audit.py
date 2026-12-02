"""Post-hoc format diagnostics on saved generations; generation/scoring stay fixed."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .core import first_json, parse_response, call_multiset


def audit(output):
    root=Path(output)
    cfg=json.loads((root/'config_rank0.json').read_text())
    for rank in range(cfg['world_size']):
        if not (root/f'complete_rank{rank}.json').exists():
            raise ValueError('Wait for all workers before final format diagnostics')
    rows=[json.loads(line) for rank in range(cfg['world_size'])
          for line in (root/f'predictions_rank{rank}.jsonl').read_text().splitlines()]
    assert len(rows)==cfg['examples'] and len({r['id'] for r in rows})==len(rows)
    counts=Counter(valid_extracted_call_format=0,extracted_names_exact=0,extracted_calls_exact=0)
    errors=Counter()
    for row in rows:
        text=first_json(row['output'])
        if text is None:
            errors['no_complete_json']+=1
            continue
        try:
            calls=parse_response(text)
        except (ValueError,TypeError) as e:
            errors[str(e).split('\n')[0][:100]]+=1
            continue
        counts['valid_extracted_call_format']+=1
        counts['extracted_names_exact']+=Counter(c['name'] for c in calls)==Counter(c['name'] for c in row['reference'])
        counts['extracted_calls_exact']+=call_multiset(calls)==call_multiset(row['reference'])
    assert counts['extracted_calls_exact']==sum(r['score']['recovered_exact'] for r in rows)
    return dict(examples=len(rows),counts=dict(counts),rates={k:v/len(rows) for k,v in counts.items()},
                extraction_errors=dict(errors),method='first_json; same parser as predefined recovered_exact; no gold-dependent selection')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    result=audit(a.output)
    (Path(a.output)/'format_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
