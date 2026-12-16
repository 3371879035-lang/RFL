"""One calibrated comparison after winner selection. Root-fold fits stored on original scales."""
from functools import lru_cache
import numpy as np
def nomination(raw,Q,axis):
 p=1/(1+np.exp(-np.clip(raw.astype(float),-30,30)))
 x=p[:,5:9].copy();x[0]=0
 gain=x[:,0]-x[:,1]
 ids=1+np.argsort(-gain[1:],kind='stable')
 j,k=map(int,ids[:2])
 # Available also to Summary; no hidden fields, no regime or tape identity.
 q=Q[j]
 u=[*x[j],gain[j]-gain[k],p[j,2]-p[0,2],p[0,2],p[j,2],
    *p[j,:2],*p[0,:2],int(axis==1),int(len(q)==0),int(len(q)==2),
    (j//2)/7, np.std(gain[1:]),x[j,2 if axis==1 else 3]]
 return dict(j=j,raw_gain=float(gain[j]),features=np.array(u),heads=x[j])
@lru_cache(None)
def coeff():
 from pathlib import Path
 return np.load('active/post.npz' if Path('active').exists() else 'post.npz')
def decide(name,out,Q,axis,summary=False):
 a=nomination(out,Q,axis)
 key=name+('_summary' if summary else '')
 t=np.r_[1.,a['features']]@coeff()[key].T
 a.update(delta=float(t.mean()),pick=(a['j'] if t.mean()>0 else 0))
 return a
