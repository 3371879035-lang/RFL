"""Prequential training-only analysis (prior models, new training trajectories). No new environment rolls."""
from core496 import head,load,raw,put,check
from audit496 import ci
from collections import defaultdict
import numpy as np
def subset(rows):
 roots=defaultdict(list)
 for x in rows:roots[x[0]].append(x)
 if not roots:return dict(n=0)
 x=np.array(rows)
 return dict(n=len(x),points_quoted_positive=int(sum(x[:,1]>0)),avg_pool=x[:,2].mean(),chosen=x[:,1].mean(),real=x[:,3].mean(),ordinary=x[:,4].mean(),equal=int(sum(x[:,5])),by_stream=ci([np.mean([v[3] for v in u]) for u in roots.values()]) if len(roots)>1 else None)
def run(k,arm):
 m=load(arm+str(k-1));rows=[]
 for r in raw('fit%d.pkl'%k):
  if r['name']!=arm+str(k-1):continue
  for w in r['paid']:
   p=head(m,w['m'],w['x'])[1:,10]
   assert p.argmax()+1==w['idx'][0]
   v=np.mean(w['y'],0)
   rows.append([r['r'],p.max(),p.mean(),v[0]-v[1],v[0]-v[-1],w['best']==w['idx'][0]])
 return dict(all=subset(rows),positive=subset([r for r in rows if r[1]>0]),nonpositive=subset([r for r in rows if r[1]<=0]))
if __name__=='__main__':
 check('lockA.json')
 report={k:{arm:run(k,arm) for arm in ('r','s')} for k in (1,2)}
 put('prequential.json',report)
 for k in report:print(k,report[k]['r'])
