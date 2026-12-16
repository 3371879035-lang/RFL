"""A feedback update with separately learnable common and conditional components."""
import numpy as np
from rfl_contestable_incumbent_v367 import fit

def basis(h):
    x=h[:,1:].astype(float);center=x.mean(0);radius=float(np.mean(np.sum((x-center)**2,axis=1))**.5)
    return center,radius
def features(h,center,radius):
    return np.column_stack((np.ones(len(h)),(h[:,1:]-center)/radius))
def learn(h,l,wi,orig,goal,u,w,center,radius,mode,ridge):
    assert np.all(h[:,0]==1) and radius>0
    f=features(h,center,radius);base=l+h@wi
    if mode=='common36':f=f[:,:1]
    if mode=='wrong_context36':
        real=f.copy()
        for o,g in set(zip(orig,goal)):
            ix=np.flatnonzero((orig==o)&(goal==g));f[ix]=real[np.roll(ix,1)]
    p,st=fit(f,base,np.zeros((f.shape[1],3)),orig,u,w,ridge)
    # Compile affine correction into original executable 33x3 layer: no new input or action at runtime.
    dw=np.zeros_like(wi);dw[0]=p[0]
    if len(p)>1:
        dw[1:]=p[1:]/radius;dw[0]-=center@dw[1:]
    return wi+dw,p,st
