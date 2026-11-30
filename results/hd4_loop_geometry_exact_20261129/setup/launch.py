import hashlib,json,subprocess,shlex
from pathlib import Path
from datetime import datetime
root=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_loop_geometry_exact_20261129')
code=Path('/data/zhangyuxuan/RavenMeZO')
accept=root/'acceptance_full32'
assert (accept/'exit_code').read_text().strip()=='0'
result=json.loads((accept/'all_summary.json').read_text())
records=[json.loads(x) for x in (accept/'measurements.jsonl').read_text().splitlines()]
audit=[x for x in records if x['event']=='direction_audit']
power=[x for x in records if x['event']=='power']
assert len(json.loads((accept/'config.json').read_text())['ids'])==32
assert result['forward_reverse_relative_rmse']<1e-3
assert max(x['jvp_vjp_relative_difference'] for x in power)<1e-3
assert max(x['primal_max_abs_error'] for x in audit+power)==0
assert result['weights_restored_exactly'] and result['peak_allocated_gib']<22
assert '16 passed' in (root/'setup/tests.log').read_text()
gate=dict(time=datetime.now().astimezone().isoformat(),passed=True,examples=32,loops=16,
          forward_reverse_relative_rmse=result['forward_reverse_relative_rmse'],
          max_jvp_vjp_relative_difference=max(x['jvp_vjp_relative_difference'] for x in power),
          peak_allocated_gib=result['peak_allocated_gib'],weights_restored_exactly=True,
          note='Acceptance tests numerical accuracy and memory only; two power products do not establish a converged rank.')
(root/'setup/acceptance_gate.json').write_text(json.dumps(gate,indent=2)+'\n')
launcher=str(code/'scripts/hd4_loop_geometry_exact_one.sh')
planned=[]
for loops,gpu in [(1,0),(2,2),(4,4),(8,5),(16,7)]:
    pids=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert not pids, f'GPU {gpu} occupied: {pids}'
    session=f'raven-geometry-exact-r{loops}'
    assert subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode!=0
    main=['bash',launcher,str(gpu),str(loops),f'loops_{loops:02d}','--save-top-direction']
    command=shlex.join(main)
    follow=None
    if loops in [4,8,16]:
        follow=['bash',launcher,str(gpu),str(loops),f'loops_{loops:02d}_leave21','--scopes','all','--exclude-example-indices','21','--fd-check-directions','0','--save-top-direction']
        command+=' && '+shlex.join(follow)
    planned.append(dict(loops=loops,gpu=gpu,session=session,command=command,main_argv=main,followup_argv=follow))
plan=dict(time=datetime.now().astimezone().isoformat(),acceptance=gate,
          code_sha256=hashlib.sha256((code/'llama_pair/loop_geometry_exact.py').read_bytes()).hexdigest(),
          planned=planned,
          trace_min=64,trace_max=256,trace_relative_se_target=.025,power_starts=2,power_max_products_each=64,
          sample_sensitivity='Same original 32-example sample, omit zero-based index 21 only in separately labelled R4/R8/R16 all-parameter follow-ups')
(root/'setup/plan.json').write_text(json.dumps(plan,indent=2)+'\n')
launched=[]
for task in planned:
    subprocess.run(['tmux','new-session','-d','-s',task['session'],task['command']],check=True)
    launched.append(dict(**task,launched_at=datetime.now().astimezone().isoformat()))
    (root/'setup/launches.json').write_text(json.dumps(launched,indent=2)+'\n')
print(json.dumps(dict(gate=gate,launched=[dict(loops=x['loops'],gpu=x['gpu'],session=x['session']) for x in launched]),indent=2))
