from pathlib import Path
import json
root=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_20261130')
p=root/'data/manifest.json'
if not p.exists():
 print('preparing');raise SystemExit(0)
m=json.loads(p.read_text())
summary={'raw':m['source_examples'],'rejected':len(m['rejected']),'stats':{k:{n:v for n,v in s.items() if n!='overlength_ids'}|{'overlength':len(s['overlength_ids'])} for k,s in m['stats'].items()}}
rows=[json.loads(l) for l in (root/'data/dev.jsonl').read_text().splitlines()]
lengths=sorted(sum(t!=-100 for t in r['labels']) for r in rows)
summary['dev_target_length']={'p50':lengths[len(lengths)//2],'p95':lengths[int(len(lengths)*.95)],'max':max(lengths),'above_512':sum(n>512 for n in lengths)}
for family in ('dense','recurrent'):
 cfg=json.loads((root.parents[1]/'llama32_pair_20261129/models'/family/'config.json').read_text())
 maximum=cfg['max_position_embeddings']
 summary[family+'_context']=maximum
 assert max(len(r['prompt_ids']) for r in rows)+512 <= maximum
(root/'setup/data_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
