"""Robustness: nomination intersections and reciprocal half split. No re-selection."""
from audit538 import *
from collections import defaultdict
rows=defaultdict(lambda:defaultdict(list))
align=read('actual_context538.json')
for a,b,t in zip(gz('dev/commit1.gz'),gz('dev/grade1.gz'),align,strict=True):
 assert a['r']==b['r']==t['r']
 if not all(sum(x)>=4 and sum(y)<=2 for x,y in b['evidence']):continue
 menu=a['changed'][2];j=t['nom'];u=t['final'];assert menu[u]==a['changed'][0]
 x,y=[np.array([sum(v[k]) for v in b['options']]) for k in ('discover','confirm')]
 x-=x[0];y-=y[0];w=(x>0)&(y>0)
 for k in ['all','held' if a['r']%2==0 else 'familiar']:
  z=rows[k]
  for key,val in dict(both=w.any(),nom=w[j],pick=w[u],direct=y[x.argmax()],reverse=x[y.argmax()],reciprocal=.5*(y[x.argmax()]+x[y.argmax()]),uniform=y[1:].mean() if len(y)>1 else 0,nom_uniform=y[j]-(y[1:].mean() if len(y)>1 else 0),net_reject=y[u]-y[j]).items():
   z[key].append(float(val))
with open('overlap.json','x') as f:json.dump({k:{u:ci(v) for u,v in z.items()} for k,z in rows.items()},f,indent=2)
print({k: (round(ci(v)['total'],2),round(ci(v)['lo']*6.25,4),round(ci(v)['hi']*6.25,4)) for k,v in rows['all'].items()})
