from pathlib import Path
import json,datetime
root=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_20261130/baseline')
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
for family in ('dense','recurrent'):
 d=root/family
 sums=[json.loads(p.read_text()) for p in sorted(d.glob('summary_rank*.json'))]
 counts={k:sum(s['counts'][k] for s in sums) for k in ('exact','recovered_exact','strict_json','valid_call_format','names_exact')}
 n=sum(s['examples'] for s in sums)
 out[family]={'examples':n,'counts':counts,'rates':{k:v/n if n else None for k,v in counts.items()},'workers':[{'rank':int(p.stem.replace('summary_rank','')),'examples':s['examples'],'assigned':s['assigned'],'elapsed':round(s['elapsed'],1),'peak_gib':round(s['peak_allocated_gib'],2)} for p,s in zip(sorted(d.glob('summary_rank*.json')),sums)],'exit_codes':{p.name:p.read_text().strip() for p in sorted(d.glob('exit_rank*'))},'complete':(d/'summary.json').exists()}
 if not sums:
  logs=sorted(d.glob('run_rank*.log'))
  out[family]['log_tail']={p.name:p.read_text()[-700:] for p in logs[:1]}
out['launcher_exit']=(root/'launcher.exit').read_text().strip() if (root/'launcher.exit').exists() else None
out['launcher_tail']=(root/'launcher.log').read_text()[-1000:] if (root/'launcher.log').exists() else None
print(json.dumps(out,indent=2))
