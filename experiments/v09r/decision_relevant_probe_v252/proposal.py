"""Frozen decision-regret proposal; no simulator, trial seeds, actual menus or oracle labels."""
from functools import lru_cache
from itertools import combinations, permutations
from math import comb
from pathlib import Path
import sys
import numpy as np
from torch import nn

HERE=Path(__file__).resolve().parent
V251=HERE.parent/"learning_opportunity_v251"
sys.path.insert(0,str(V251))
from ancestor import core, frozen, copy_memory, V250
from head import binary_choice

ALL=np.arange(16); MENUS=np.asarray(list(combinations(ALL,2)))
U,V=MENUS.T
TS=np.r_[U,V]; OS=np.r_[V,U]
TRANS=np.array([((core.BITS[:,p]@(1<<np.arange(4)))^c) for p in permutations(range(4)) for c in range(16)])


@lru_cache(None)
def plus(a,b,c,d):
    """E[(X-Y)+] for integer-shape independent betas."""
    n=a+b-1; m=c+d-1
    return sum(comb(n,i)*comb(m,j)/comb(n+m,i+j) for i in range(a) for j in range(c,m+1))/(n+m+1)


def posterior_moments(mem):
    w,ph,mu=mem.prediction()
    table=np.zeros((len(w),2,2)); mixed=np.zeros((len(w),2,2,2))
    theta=(1.+mem.s)/(2.+mem.n)
    for h in range(len(w)):
        alpha=(1+mem.s[h]).tolist(); beta=(1+mem.n[h]-mem.s[h]).tolist()
        for t,o in ((0,1),(1,0)):
            a,b,c,d=alpha[o],beta[o],alpha[t],beta[t]
            table[h,t,o]=plus(a,b,c,d)
            mixed[h,t,o,o]=theta[h,o]*plus(a+1,b,c,d)
            mixed[h,t,o,t]=theta[h,t]*plus(a,b,c+1,d)
    H=np.arange(len(w))[None,:]
    t=mem.b[TS];o=mem.b[OS]
    wr=table[H,t,o]@w
    m0=mixed[H,t,o,0];m1=mixed[H,t,o,1]
    cov=(m0@w)[:,None]+((m1-m0)*w)@mem.b.T-wr[:,None]*mu
    per=(cov*cov)/(mu*(1-mu))[None,:]
    diverse=np.any(mem.b!=mem.b[0],axis=0)
    omn=float((theta[:,0]+diverse*table[:,0,1])@w)  # all constant units use side zero
    return mu,omn-mu,per


def after_all(mem):
    vals=np.empty((16,2,16))
    for a in ALL:
        for y in (0,1):
            m=copy_memory(mem);m.observe(a,y);vals[a,y]=m.prediction()[2]
    return vals


def menu_weights(pair):
    q=np.full(len(MENUS),1/len(MENUS))
    if pair is not None:
        q*=.5
        ix=np.flatnonzero((U==pair[0])&(V==pair[1])).item()
        q[ix]+=.5
    return q


def build_scores(mu,rho,per,after,pair):
    q=menu_weights(pair)
    l=np.round(mu[U],12);r=np.round(mu[V],12)
    left=(l>r).astype(float)+.5*(l==r)
    info=np.r_[q*left,q*(1.-left)]@per
    merit=info/(rho*rho)
    def L(m):return np.maximum(m[...,U],m[...,V])@q
    lv=L(after);delta=(1-mu)*lv[:,0]+mu*lv[:,1]-L(mu)
    return dict(info=info,merit=merit,static=mu+32*delta)


def nominate(scores,mu,g,u):
    options=ALL[ALL!=g]
    # If equally informative per cost, prefer the more productive real action.
    v=np.round(scores["merit"],12);opt=options[v[options]==max(v[options])]
    new=core.choose_max(mu,opt,u)
    old=core.choose_max(scores["static"],options,u)
    cost=options[np.round(mu[options],12)==np.round(mu[new],12)]
    return old,new,int(cost[int(u*len(cost))]),len(cost)


def stabilizer(n,s,g,pair):
    keep=(TRANS[:,g]==g)&(n[TRANS]==n).all(1)&(s[TRANS]==s).all(1)
    if pair is not None:
        keep&=(np.sort(TRANS[:,list(pair)],axis=1)==np.array(pair)).all(1)
    return TRANS[keep]


def simulate(mem,roots,after,pair,rng,k=256,hor=32):
    """Same V251 paired-control-variate dynamics, with shared draws across distinct proposals."""
    w=mem.prediction()[0];B=mem.b.astype(bool);h=rng.choice(len(w),size=k,p=w)
    th=rng.beta(1.+mem.s[h],1.+mem.n[h]-mem.s[h]); truth=np.where(B[:,h].T,th[:,1:2],th[:,:1])
    left=rng.integers(0,16,(hor,k));right=rng.integers(0,15,(hor,k));right+=right>=left
    left,right=np.minimum(left,right),np.maximum(left,right)
    thresh=rng.random((hor+1,k));tie=rng.random((hor,k))
    if pair is not None:
        recurring=rng.random((hor,k))<.5
        left=np.where(recurring,pair[0],left);right=np.where(recurring,pair[1],right)
    nr=len(roots);m=nr*k
    idx=np.tile(np.arange(k),nr);ii=np.arange(m);root=np.repeat(roots,k)
    ww=np.tile(w,(m,1));n0=np.tile(mem.n[:,0]+2.,(m,1));n1=np.tile(mem.n[:,1]+2.,(m,1))
    p0=np.tile((mem.s[:,0]+1)/(mem.n[:,0]+2),(m,1));p1=np.tile((mem.s[:,1]+1)/(mem.n[:,1]+2),(m,1))
    def advance(a,y):
        mask=B[a];yb=y[:,None];pred=np.where(mask,p1,p0)
        ww[:]*=np.where(yb,pred,1-pred);ww[:]/=ww.sum(1,keepdims=True)
        n0[:]+=~mask;n1[:]+=mask;p0[:]+=(~mask)*(yb-p0)/n0;p1[:]+=mask*(yb-p1)/n1
    y=thresh[0,idx]<truth[idx,root];advance(root,y)
    fixed=after[root,y.astype(int)];shift=np.zeros(m)
    for t in range(hor):
        i,j=left[t,idx],right[t,idx]
        wp=ww*(p1-p0);base=np.einsum("ij,ij->i",ww,p0)
        a=binary_choice(i,j, base+np.einsum("ij,ij->i",wp,B[i]),base+np.einsum("ij,ij->i",wp,B[j]),tie[t,idx])
        af=binary_choice(i,j,fixed[ii,i],fixed[ii,j],tie[t,idx])
        shift+=truth[idx,a]-truth[idx,af]
        if t+1<hor:advance(a,thresh[t+1,idx]<truth[idx,a])
    shift=shift.reshape(nr,k)
    return shift-shift[0]


class RelevantPractice(nn.Module):
    def __init__(self,encoder):
        super().__init__();self.encoder=encoder;self.requires_grad_(False);self.eval()

    def forward(self,mem,g,u,balanced,pair,parts,blind,rngs,k=256):
        mu,rho,per,after=parts;sc=build_scores(mu,rho,per,after,pair)
        bo,bn,bc,nc=nominate(sc,mu,g,u)
        choices=dict(old=bo,relevant=bn,balanced=balanced,cost=bc,blind=bn if blind is None else blind)
        roots=list(dict.fromkeys([g]+list(choices.values())))
        gaps=sc["static"][roots]-sc["static"][g]
        roll=np.array([simulate(mem,roots,after,pair,r,k=k) for r in rngs])
        batch=gaps[None,:]+roll.mean(axis=-1);dyn=batch.mean(axis=0)
        policies=dict(ordinary=g,old_static32=bo if round(float(sc["static"][bo]-sc["static"][g]),12)>0 else g)
        static8=.75*(mu[bo]-mu[g])+.25*(sc["static"][bo]-sc["static"][g])
        policies["old_static8"]=bo if round(float(static8),12)>0 else g
        policies["direct_relevant"]=bn if np.round(sc["merit"][bn],12)>np.round(sc["merit"][g],12) else g
        for name,a in choices.items():
            policies["force_"+name]=a
            policies["route_"+name]=a if round(float(dyn[roots.index(a)]),12)>0 else g
        return dict(roots=roots,candidates=choices,policies=policies,cost_class=nc,
                    mu=mu.tolist(),rho=rho.tolist(),info=sc["info"].tolist(),merit=sc["merit"].tolist(),
                    static=sc["static"].tolist(),dynamic_gaps=dyn.tolist(),batch_gaps=batch.tolist(),
                    simulator_worlds=2*k,simulator_choice_reads=2*k*len(roots)*32)
