"""Paired handwritten continuation head. Simulated outcomes do not enter lived memory."""
import numpy as np
from torch import nn
from ancestor import core, copy_memory

ALL=tuple(range(16))
RANK=np.arange(16)/120.


def candidates(mem,u0,u1):
    mu=mem.prediction()[2]
    g=core.choose_max(mu,ALL,u0)
    v=mem.trial_scores("value")
    b=core.choose_max(v,[a for a in ALL if a!=g],u1)
    gap0=float(mu[b]-mu[g])
    gap32=float(v[b]-v[g])
    return g,b,gap0,gap32


def read_after(m,g,b):
    vals=[]
    for a in (g,b):
        v=[]
        for y in (0,1):
            m1=copy_memory(m); m1.observe(a,y)
            v.append(m1.prediction()[2])
        vals.append(v)
    return np.asarray(vals)


def binary_choice(left,right,vl,vr,u):
    vl=np.round(vl,12); vr=np.round(vr,12)
    return np.where((vl>vr)|((vl==vr)&(u<.5)),left,right)


def correction_batch(mem,g,b,k,horizon,rng,after=None):
    """MC correction in units of additional successes, per posterior sampled world."""
    after=read_after(mem,g,b) if after is None else after
    w=mem.prediction()[0]
    policy_B=mem.b.astype(bool)
    H=len(w)
    h=rng.choice(H,size=k,p=w)
    th=rng.beta(1.+mem.s[h],1.+mem.n[h]-mem.s[h])
    # evaluator for imagined outcomes only; not an input to the action selector.
    truth=np.where(policy_B[:,h].T,th[:,1:2],th[:,:1])
    l=rng.integers(0,16,(horizon,k)); r=rng.integers(0,15,(horizon,k))
    r+=r>=l
    l,r=np.minimum(l,r),np.maximum(l,r)
    threshold=rng.random((horizon+1,k)); tie=rng.random((horizon,k))
    idx=np.tile(np.arange(k),2); ii=np.arange(2*k)
    root=np.repeat((0,1),k); a=np.repeat((g,b),k)
    weights=np.tile(w,(2*k,1))
    n0=np.tile((mem.n[:,0]+2.).astype(float),(2*k,1)); n1=np.tile((mem.n[:,1]+2.).astype(float),(2*k,1))
    p0=np.tile((1+mem.s[:,0])/(2+mem.n[:,0]),(2*k,1)); p1=np.tile((1+mem.s[:,1])/(2+mem.n[:,1]),(2*k,1))

    def observe_virtual(action,ys):
        mask=policy_B[action]; y=ys[:,None]
        pred=np.where(mask,p1,p0)
        weights[:]*=np.where(y,pred,1.-pred)
        weights[:]/=weights.sum(1,keepdims=True)
        n1[:]+=mask; n0[:]+=~mask
        p1[:]+=mask*(y-p1)/n1
        p0[:]+=(~mask)*(y-p0)/n0

    y=threshold[0,idx]<truth[idx,a]
    observe_virtual(a,y)
    fixed=after[root,y.astype(int)]
    shift=np.zeros(2*k)
    for t in range(horizon):
        x,z=l[t,idx],r[t,idx]
        weighted=weights*(p1-p0)
        base=np.einsum("ij,ij->i",weights,p0)
        mx=base+np.einsum("ij,ij->i",weighted,policy_B[x])
        mz=base+np.einsum("ij,ij->i",weighted,policy_B[z])
        a=binary_choice(x,z,mx,mz,tie[t,idx])
        af=binary_choice(x,z,fixed[ii,x],fixed[ii,z],tie[t,idx])
        shift+=truth[idx,a]-truth[idx,af]
        if t+1<horizon:
            y=threshold[t+1,idx]<truth[idx,a]
            observe_virtual(a,y)
    return shift[k:]-shift[:k]


class LearningOpportunity(nn.Module):
    def __init__(self,encoder):
        super().__init__()
        self.encoder=encoder
        self.requires_grad_(False)
        self.eval()

    def forward(self,mem,tieg,tieb,rngs,k=256,horizon=32):
        g,b,gap0,gap32=candidates(mem,tieg,tieb)
        base=gap0+horizon/32.*(gap32-gap0)
        after=read_after(mem,g,b)
        shifts=np.array([correction_batch(mem,g,b,k,horizon,r,after) for r in rngs])
        delta=float(base+shifts.mean())
        def use(a):return int(round(float(a),12)>0)
        return dict(g=g,b=b,gap0=gap0,static32=gap32,static8=gap0+.25*(gap32-gap0),
                    static=base,dynamic=delta,correction=delta-base,
                    batch_gaps=(base+shifts.mean(axis=1)).tolist(),
                    mc_se=float(shifts.std(ddof=1)/np.sqrt(shifts.size)),
                    choices=dict(ordinary=0,always_b=1,static32=use(gap32),
                                 static8=use(gap0+.25*(gap32-gap0)),learning=use(delta)))
