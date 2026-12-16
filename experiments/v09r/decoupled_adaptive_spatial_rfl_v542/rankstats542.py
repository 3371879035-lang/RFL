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
 return res
