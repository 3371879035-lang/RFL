"""Frozen-program support, not a change to formal evaluation."""
from audit537 import *
from collections import Counter
m=Counter()
for x,y in zip(gz('dev/commit1.gz'),gz('dev/grade1.gz'),strict=True):
 if not all(sum(i)>=4 and sum(j)<=2 for i,j in y['evidence']):continue
 Q=x['changed'][2];o=x['old']
 m['same_base']+=all(q[:4]==o[:4] for q in Q)
 m['has_alt']+=len(Q)>1
 m['same_all']+=len(Q)==1
 m['total']+=len(Q)
 m['prefix_2_30']+=o[0]==2 and o[3]==30
 m['history_at_most10']+=len([v for v in x['warm'] if v[2]])<=10
with open('base.json','x') as f:json.dump(m,f,indent=2)
