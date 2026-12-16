"""Post hoc placement vs role proportions, kept separate from the adopted policy and predeclared outcomes."""
from pathlib import Path
from collections import defaultdict,Counter
from random import Random
import json,gzip
import numpy as np
E=Path(__file__).resolve().parent; F=('veto','closed','alt');M=('end','path','relative');stats={m:Counter() for m in M};gates={}
for i in range(8):
    outcomes={};actions={};strata=defaultdict(list)
    with gzip.open(E/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            q=json.loads(line)
            if q['event']=='origin':
                rs=q['banks']['held'];co=(['positive','at0','positive','at1']*(len(rs)//4+1))[:len(rs)]
                Random(q['seed']*53+137).shuffle(co);slot=dict(zip(rs,co))
            if q['event']=='retain':
                w=q['verdict']['profiles'];ne=[(o,n) for o,n in zip(w['current'],w['draft']) if n!=o]
                gates[i]=dict(strictly_better=sum((o&n)==o for o,n in ne),strictly_worse=sum((o&n)==n for o,n in ne),trade=sum(o&n not in (o,n) for o,n in ne),same=24-len(ne))
            if q.get('phase')!='held' or q.get('tag')!='policy':continue
            r,m=q['root'],q['arm']
            if q['event']=='path' and m in F:outcomes[r,m]=q['Z']
            if q['event']=='choice' and m in M and q['site']:
                s=q['site'];actions[r,m]=(s['d'],s['actions'])
    for r in rs:
        if (r,'end') not in actions:continue
        picks,identities=zip(*(actions[r,m] for m in M));assert all(z==identities[0] for z in identities)
        strata[slot[r],tuple(identities[0])].append(([outcomes[r,m] for m in F],picks))
    for m in M:
        for rec in strata.values():
            yy,act=zip(*rec);Y=np.array(yy);a=np.array(act)[:,M.index(m)]
            stats[m]['uniform_with_same_counts']+=sum(float(np.mean(Y[:,k]==3))*int((a==k).sum()) for k in range(3))
            stats[m]['actual']+=int((Y[np.arange(len(a)),a]==3).sum());stats[m]['eligible']+=len(rec);stats[m]['strata']+=1
for m,s in stats.items():s['excess_over_same_counts']=s['actual']-s['uniform_with_same_counts']
with (E/'placement.json').open('x',encoding='utf8') as f:json.dump(dict(post_hoc=True,placement=stats,panel_by_source=gates),f,indent=2);f.write('\n')
print(stats,gates)
