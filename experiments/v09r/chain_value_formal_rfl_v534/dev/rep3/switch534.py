"""One calibrated comparison after winner selection. Root-fold fits stored on original scales."""
from functools import lru_cache
import numpy as np
from pathlib import Path
def keyfor(arm,axis):
 return arm+{0:'_none',3:'_all'}.get(axis,'')
def design(p,axis):
 if axis in (0,3):
  z=p[1:,[5,6,7,8,0,1,2]]
  return z-z.mean(0)
 z=p[1:,[5,6,6+axis,9-axis,axis-1,2-axis,2]]
 return z-z.mean(0)
@lru_cache(None)
def ranks():return dict(np.load('rank.npz'))
def nomination(raw,Q,axis,beta=None):
 p=1/(1+np.exp(-np.clip(raw.astype(float),-30,30)))
 x=p[:,5:9].copy();x[0]=0
 gain=x[:,0]-x[:,1]
 if beta is not None:gain[1:]+=design(p,axis)@beta
 ids=1+np.argsort(-gain[1:],kind='stable')
 j,k=map(int,ids[:2])
 # Available also to Summary; no hidden fields, no regime or tape identity.
 q=Q[j]
 u=[*x[j],gain[j]-gain[k],p[j,2]-p[0,2],p[0,2],p[j,2],
    *p[j,:2],*p[0,:2],int(axis==1),int(len(q)==0),int(len(q)==2),
    (j//2)/7, np.std(gain[1:]),x[j,2 if axis==1 else 3] if axis in (1,2) else x[j,2:4].mean()]
 return dict(j=j,raw_gain=float(x[j,0]-x[j,1]),features=np.array(u),heads=x[j])
@lru_cache(None)
def coeff():
 from pathlib import Path
 return np.load('active/post.npz' if Path('active').exists() else 'post.npz')
def typed(x):
 o,ab=x[13:15];b=1-o-ab
 return np.r_[x,b,ab*x[2:4],b*x[2:4],o*x[2:4]]
@lru_cache(None)
def modes():
 import json
 return json.loads(Path('active/nom.json').read_bytes()) if Path('active/nom.json').exists() else {}
def decide(name,out,Q,axis,summary=False):
 key=name+('_summary' if summary else '')
 if axis in (0,3):key=keyfor(name,axis)
 a=nomination(out,Q,axis,ranks()[key].mean(0) if Path('rank.npz').is_file() and modes().get(key)!='plain' else None)
 x=a['features'];w=coeff()[key]
 t=np.r_[1.,typed(x) if w.shape[1]==26 else x]@w.T
 a.update(delta=float(t.mean()),pick=(a['j'] if t.mean()>0 else 0))
 return a
