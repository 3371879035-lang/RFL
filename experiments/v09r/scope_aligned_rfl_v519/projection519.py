"""Orthogonal contrast split of aggregate relative error gain. Descriptive, not a new gate."""
from audit519 import *
out={}
P=raw('T.transfer');G=raw('T.grade')
for k in ('Pre','Mismatch','Summary','StrongFull'):
 rows=[]
 for p,g in zip(P,G,strict=True):
  if k not in p['pred']:continue
  f=p['f'];a,b=[p['pred'][u][f,2] for u in ('Full',k)]
  y=g[0][:,f,2].astype(float)
  i,j=a.argmax(),b.argmax()
  u,v=center(a-y),center(b-y)
  total=np.mean(v**2-u**2)
  contrast=np.mean((v[:,i]-v[:,j])**2-(u[:,i]-u[:,j])**2)/(2*len(f))
  rows.append((total,total if i==j else 0,total if i!=j else 0,contrast,total-contrast))
 arr=np.array(rows)
 out[k]={name:ci(vec) for name,vec in zip(('total','same','different','chosen_axis','remainder'),arr.T)}
 assert abs(out[k]['total']['mean']-read('RESULTS.json')['T']['transfer'][k]['relative']['mean'])<1e-10
 print(k,arr.mean(0),out[k]['chosen_axis'])
save('projection.json',out)
