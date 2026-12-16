"""Learn where a real investigation changes a different task's decision for the better."""
import numpy as np
from scipy.special import logsumexp
ARMS=('U','P','L','K','T')
ORDER=('Z','O',*ARMS)
V=np.array([-1.,0.,1.])
def probs(x):return np.exp(x-logsumexp(x,axis=1,keepdims=True))
def empty_history():return np.empty((0,33)),np.empty((0,3)),np.empty(0,dtype=int)
def append_history(history,h,l,y):
    return tuple(np.concatenate((a,b),axis=0) for a,b in zip(history,(h,l,y)))
def hessian(h,l,W,ridge):
    d=W.size;reg=np.eye(d)*ridge
    if not len(h):return reg
    p=probs(l+h@W);hh=np.empty((h.shape[1],3,h.shape[1],3))
    for a in range(3):
        for b in range(3):hh[:,a,:,b]=h.T@(h*((float(a==b)-p[:,b])*p[:,a])[:,None])
    return reg+hh.reshape(d,d)
def margin_sens(h,p,H,reader):
    # For each hypothetical class: exact derivative at zero ticket weight, not the finite update.
    offs=np.eye(3)[None,:,:]-p[:,None,:]
    grad=np.einsum('nf,nkc->nkfc',h,offs).reshape(len(h),3,H.shape[0])
    rr=(reader[:,:,None]*V[None,None,:]).reshape(len(reader),H.shape[0])
    return (np.linalg.solve(H,rr.T).T@grad.reshape(-1,H.shape[0]).T).reshape(len(reader),len(h),3)
def features(pub,h,l,ok,W,past,ridge):
    n=len(pub);p=probs(l+h@W);p0=probs(l);g=p[:,2]-p[:,0]
    m=(l+h@W)@V
    H=hessian(past[0],past[1],W,ridge)
    idx=np.flatnonzero(ok)
    extra=np.zeros((n,3,3))
    if len(idx):
        deriv=margin_sens(h,p,H,h[idx])
        other=idx[:,None]!=np.arange(n)[None,:]
        den=np.maximum(1,other.sum(0))[:,None]
        new=m[idx,None,None]+deriv>0.;before=(m[idx]>0)[:,None,None]
        extra[:,:,0]=((new&~before)*other[:,:,None]).sum(0)/den
        extra[:,:,1]=((~new&before)*other[:,:,None]).sum(0)/den
        extra[:,:,2]=(abs(deriv)*other[:,:,None]).sum(0)/den
    extra=extra.reshape(n,9)
    ex=(p[:,:,None]*extra.reshape(n,3,3)).sum(1)
    return np.column_stack((pub,p0,p,g,m,np.full(n,np.log1p(len(past[2]))),extra,ex))
def branch_credit(h,base_margin,y,W0,alternatives):
    # y already denotes the actual value of reversing the incumbent on each consensual receiver.
    m=base_margin+h@(W0@V);ds=np.column_stack([w@V for w in alternatives]) if len(alternatives) else np.empty((h.shape[1],0))
    flip=(base_margin[:,None]+h@ds>0.).astype('i2')-(m>0.).astype('i2')[:,None]
    c=flip*y[:,None]
    return np.array([(flip!=0).sum(0),(c>0).sum(0),(c<0).sum(0),c.sum(0)],dtype='i8').T
def fit_rank(X,K,T,ridge):
    mean=X.mean(0);scale=X.std(0);scale[scale<1e-6]=1.
    A=(X-mean)/scale;target=np.column_stack((K,T));bias=target.mean(0)
    W=np.linalg.solve(A.T@A+ridge*np.eye(A.shape[1]),A.T@(target-bias))
    return dict(mean=mean,scale=scale,W=W,bias=bias)
def rank(model,X):return ((X-model['mean'])/model['scale'])@model['W']+model['bias']
