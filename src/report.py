from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import argparse
p=argparse.ArgumentParser(); p.add_argument('--output',default='outputs'); a=p.parse_args(); root=Path(a.output)
df=pd.concat([pd.read_csv(f) for f in root.rglob('metrics.csv') if f.parent!=root],ignore_index=True)
df.to_csv(root/'all_runs.csv',index=False)
keys=['dataset','model','augment','generator','condition','level']; cols=['accuracy','f1','auroc','precision','recall']
summary=df.groupby(keys)[cols].agg(['mean','std','count']); summary.to_csv(root/'summary.csv')
g=df[df.dataset=='genimage']; base=g[g.generator=='sd14'].drop(columns=['generator']); gap=g.merge(base,on=['dataset','model','augment','seed','condition','level'],suffixes=('','_seen')); gap['gap']=gap.accuracy_seen-gap.accuracy; gap.to_csv(root/'generalization_gaps.csv',index=False)
for (dataset,generator,condition),d in df[df.condition!='clean'].groupby(['dataset','generator','condition']):
    fig,ax=plt.subplots()
    for (model,aug),s in d.groupby(['model','augment']):
        t=s.groupby('level').accuracy.agg(['mean','std']); ax.errorbar(t.index,t['mean'],yerr=t['std'].fillna(0),marker='o',label=f'{model} aug={aug}')
    ax.set(xlabel=condition,ylabel='Accuracy',ylim=(0,1.05),title=f'{dataset}: {generator}'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(root/f'{dataset}_{generator}_{condition}.png'); plt.close(fig)
