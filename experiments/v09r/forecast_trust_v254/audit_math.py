"""Independent readback math: closed-form sufficients and Gaussian quadrature, no learner import."""
import itertools,math
import numpy as np
from numpy.polynomial.legendre import leggauss
ALL=np.arange(16,dtype=int); H=np.arange(11)
G=np.column_stack([np.zeros(16,dtype=int)]+[(ALL>>i)&1 for i in range(4)]+[2*((ALL>>i)&1)+((ALL>>j)&1) for i,j in itertools.combinations(range(4),2)])
ENC=(G[:,:,None]==np.arange(4)).reshape(16,-1).astype(np.int16)
LP=np.log([1/3]+[1/12]*4+[1/18]*6)
LF=np.array([math.lgamma(i+1) for i in range(70)])
Q,W=leggauss(35);Q=(1+Q)/2;W=W/2
def logsum(x):
    u=x.max(axis=-1,keepdims=True)
    return (u+np.log(np.exp(x-u).sum(axis=-1,keepdims=True)))[...,0]
def expect(n,s,opts):
    b=lambda s,n:LF[s]+LF[n-s]-LF[n+1]
    N=len(n);nn=(n@ENC).reshape(-1,11,4);ss=(s@ENC).reshape(-1,11,4)
    lw=LP+b(ss,nn).sum(-1);z=logsum(lw)
    g=G[opts];row=np.arange(N)[:,None,None]
    nn=nn[row,H,g];ss=ss[row,H,g]
    na=n[np.arange(N)[:,None],opts][:,:,None];sa=s[np.arange(N)[:,None],opts][:,:,None]
    lm=lw[:,None,:]+b(ss-sa,nn-na)-b(ss,nn);zm=logsum(lm)
    t=(np.exp(lm-zm[:,:,None])*(1.+ss-sa)/(2.+nn-na)).sum(-1)
    d=((1.+sa)/(2.+na))[:,:,0]
    j=(np.exp(lw-z[:,None])[:,None,:]*((1.+ss)/(2.+nn))).sum(-1)
    link=1/(1+np.exp(-(z[:,None]-zm-b(sa,na)[:,:,0])))
    return np.stack([t,d,j,link],axis=-1)
def before_counts(c,init_n=None,init_s=None):
    a=(c>>1)[...,None]==ALL
    s=a*(c%2)[...,None]
    n=np.cumsum(a,axis=-2,dtype=np.int16)-a;s0=np.cumsum(s,axis=-2,dtype=np.int16)-s
    if init_n is not None:n+=init_n;s0+=init_s
    return n,s0
def quad_step(gl,lo,ids,acts,y,quotes):
    loc=lo[ids,acts];p=np.where(y[:,None],quotes[:,:2],1-quotes[:,:2])
    mult=p[:,1,None]+(p[:,0,None]-p[:,1,None])*Q
    newl=loc*mult;newl/=newl.sum(-1,keepdims=True)
    newg=gl*mult;newg/=newg.sum(-1,keepdims=True)
    lo[ids,acts]=newl;gl[:]=newg
    return np.stack([newl@Q,newg@Q],axis=-1)
def maxerr(x,y):return float(np.max(np.abs(x-y),initial=0))
def audit(common,warm,opts,codes,features,post,chosen,sel,valid):
    # Active trajectories x time, unused padded menu column excluded.
    B,T=codes.shape;ids=np.arange(B);n0,s0=before_counts(common)
    expected=expect(n0,s0,(common>>1)[:,None])[:,0,:]
    err=maxerr(expected,warm[:,[0,1,2,5]])
    hg=W.copy()[None,:];hl=np.tile(W,(1,16,1));ii=np.array([0])
    for t,code in enumerate(common):
        a=int(code>>1);p=warm[[t]]
        err=max(err,maxerr([hl[0,a]@Q,hg[0]@Q],p[0,3:5]))
        err=max(err,maxerr(quad_step(hg,hl,ii,np.array([a]),np.array([code%2]),p)[0],p[0,6:8]))
    a=(common>>1)[:,None]==ALL;ni=a.sum(0,dtype=np.int16);si=(a*(common%2)[:,None]).sum(0,dtype=np.int16)
    n,s=before_counts(codes,ni,si)
    eo=expect(n.reshape(-1,16),s.reshape(-1,16),np.maximum(opts.reshape(-1,3),0)).reshape(B,T,3,4)
    err=max(err,maxerr(eo[valid],features[...,[0,1,2,5]][valid]))
    gl=np.repeat(hg,B,axis=0);lo=np.repeat(hl,B,axis=0)
    for t in range(T):
        legal=valid[:,t];menu=opts[:,t];pred=features[:,t]
        lv=lo[ids[:,None],menu,:]@Q;gv=(gl@Q)[:,None]+np.zeros_like(lv)
        err=max(err,maxerr(lv[legal],pred[:,:,3][legal]),maxerr(gv[legal],pred[:,:,4][legal]))
        new=quad_step(gl,lo,ids,codes[:,t]>>1,codes[:,t]%2,sel[:,t])
        err=max(err,maxerr(new,post[:,t]))
    assert err<4e-12,err
    return err
def truth(f,t):
    i=t["positions"]
    if f=="random_four_cell":return np.array(t["rates"])[2*((ALL>>i[0])&1)+((ALL>>i[1])&1)]
    if f=="null_noise":return np.full(16,(t["p_good"]+t["p_bad"])/2)
    hits=np.stack([((ALL>>j)&1)==v for j,v in zip(i,t["harmful_levels"])])
    bad={"single":hits[0],"either":hits.any(0),"joint":hits.all(0),"parity":hits.sum(0)%2==1,"three_way_parity":hits.sum(0)%2==1}[f]
    return np.where(bad,t["p_bad"],t["p_good"])
