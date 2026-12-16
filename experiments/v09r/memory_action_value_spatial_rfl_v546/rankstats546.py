"""Standalone held-training-head selection; no simulator imports."""
import numpy as np
def choose_head(rows,base):
 res={}
 assert len(rows)==384
 for arm in 'rsdx':
  metrics={};valid=0
  for mode in ('direct','product'):
   n=hit=0;err=0.
   for i,row in enumerate(rows):
    assert row['root']==base+14*10**9+2*i+1
    if 'Y' not in row:continue
    y=np.asarray(row['Y']);p=np.asarray(row[arm][mode])
    assert y.shape==(len(p),12)
    hit+=int(y[p.argmax()].sum());n+=1
    err+=float(np.var(y.mean(1)-p))
   assert n>=192
   metrics[mode]=[hit,-err]
  res[arm]=dict(metrics=metrics,n=n,selected=max(metrics,key=metrics.get))
  mode=res[arm]['selected']
  # train-only least squares of centered process update; common offset is immaterial
  num=den=0.
  for row in rows:
   if 'Y' not in row:continue
   v=row[arm];pre=np.array(v['pre_'+mode]);d=np.array(v[mode])-pre
   num+=float(np.mean((d-d.mean())*(np.mean(row['Y'],1)-pre)))
   den+=float(d.var())
  res[arm].update(alpha=float(np.clip(num/max(1e-20,den),0,1)),signal=num,cost=den)
 return res
