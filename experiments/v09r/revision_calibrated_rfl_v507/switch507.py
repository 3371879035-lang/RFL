"""One calibrated comparison after winner selection. Root-fold fits stored on original scales."""
from functools import lru_cache
import numpy as np
def nomination(raw,Q,axis,fixed=None):
 p=1/(1+np.exp(-np.clip(raw.astype(float),-30,30)))
 x=p[:,5:9].copy();x[0]=0
 gain=x[:,0]-x[:,1]
 ids=1+np.argsort(-gain[1:],kind='stable')
 j=int(ids[0] if fixed is None else fixed);k=int(ids[ids!=j][0])
 # Available also to Summary; no hidden fields, no regime or tape identity.
 q=Q[j]
 u=[*x[j],gain[j]-gain[k],p[j,2]-p[0,2],p[0,2],p[j,2],
    *p[j,:2],*p[0,:2],int(axis==1),int(len(q)==0),int(len(q)==2),
    (j//2)/7, np.std(gain[1:]),x[j,2 if axis==1 else 3]]
 return dict(j=j,raw_gain=float(gain[j]),features=np.array(u),heads=x[j])
@lru_cache(None)
def coeff():
 return np.load('post.npz')
def changes(x,s):
 # same challenger, not differences between two argmaxes
 return (x-s)[...,[0,1,2,3,4,5,6,8,9,10,11,16,17]]
def design(d,b):
 sign=np.where(np.asarray(b)>0,-1.,1.)
 return np.concatenate([sign[...,None]*d,d],axis=-1)
def decide(name,out,Q,axis,summary=False,baseline=None):
 a=nomination(out,Q,axis)
 m=out if summary else baseline
 s=nomination(m,Q,axis,a['j'])
 b=float((coeff()[name+'_summary']@np.r_[1.,s['features']]).mean())
 rev=None
 if not summary:
  d=changes(a['features'],s['features'])
  rev=float((coeff()[name]@design(d,b)).mean()-abs(b))
  a.update(summary_out=m,base=b,revision=rev,match=nomination(m,Q,axis)['j']==a['j'])
  delta=rev if b<=0 else -rev
 else:delta=b
 accept=(b>0) != (rev is not None and rev>0)
 a.update(delta=delta,pick=a['j'] if accept else 0)
 return a
