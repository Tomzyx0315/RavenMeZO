"""Render the measured signal/cost comparison and first-order loss predictions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--root',required=True)
args=p.parse_args()
root=Path(args.root)
summary=json.loads((root/'curvature_summary.json').read_text())
modes=['initial','full','mezo']
labels=['Released model','Full FO final','MeZO final']
colors=['#4c78a8','#f58518','#54a24b']
fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
x=np.arange(3)
for offset,key,label,color in [(-.24,'mean_linear_change','First-order gain','#4c78a8'),
                               (0,'mean_curvature_cost','Curvature cost','#e45756'),
                               (.24,'mean_actual_change','Actual loss decrease','#54a24b')]:
    vals=[summary['runs'][m][key] for m in modes]
    if key!='mean_curvature_cost': vals=[-v for v in vals]
    axes[0].bar(x+offset,vals,.24,label=label,color=color)
axes[0].set_xticks(x,labels)
axes[0].set_ylabel('Mean change in fixed-batch CE')
axes[0].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
axes[0].legend(frameon=False,fontsize=9)
axes[0].set_title('32 directions per checkpoint; SGD lr = 1e-5')
limits=[]
for mode,label,color in zip(modes,labels,colors):
    rows=[json.loads(s) for s in (root/mode/'measurements.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['event']=='direction']
    a=[r['predicted_linear_change'] for r in rows]
    b=[r['actual_change'] for r in rows]
    axes[1].scatter(a,b,label=label,color=color,s=20,alpha=.75)
    limits.extend(a+b)
lo,hi=min(limits),max(limits)
axes[1].plot([lo,hi],[lo,hi],color='#555555',linestyle='--',linewidth=1)
axes[1].set_xlabel('Exact first-order loss prediction')
axes[1].set_ylabel('Actual loss change')
axes[1].set_title('Paired directions, fixed data and random state')
axes[1].ticklabel_format(axis='both',style='sci',scilimits=(0,0))
axes[1].legend(frameon=False,fontsize=9)
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
fig.savefig(root/'curvature_diagnostic.png',dpi=180)
fig.savefig(root/'curvature_diagnostic.pdf')
