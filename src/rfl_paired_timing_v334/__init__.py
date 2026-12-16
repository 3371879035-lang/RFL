"""A stopping policy trained on paid whole-task outcomes, not retrospective time labels."""
from dataclasses import dataclass
from random import Random
import numpy as np
import torch

def coin(seed,root,tick):
    return Random((seed*100000019+root)*31+tick).random()

def features(f,h,action,probs):
    x=np.asarray(f.now.current,dtype=float); prev=np.asarray(f.now.past,dtype=float)
    small=np.r_[1.,f.now.tick/13.,len(h)/13.,np.eye(4)[action]]
    mask=int(x[-1])
    extra=np.r_[np.arcsinh(x[1:8])/2,np.arcsinh(x[1:8]-prev[1:8])/2,np.arcsinh(prev[10:])/2,
                float(bool(mask&1)),float(bool(mask&2)),np.eye(4)[f.now.action],probs]
    return np.r_[small,extra/max(1.,np.linalg.norm(extra))]

@dataclass
class Case:
    X: object
    y: object
    old: float

def expected(x,d,old,w):
    if not len(x):return float(old)
    q=1./(1.+np.exp(-np.asarray(x)[:,:len(w)]@w))
    v=float(old)
    for s,y in reversed(list(zip(q,d))):v=float(s*y+(1.-s)*v)
    return v

class Timing:
    def __init__(self,context):
        self.d=34 if context else 7
        self.w=np.zeros(self.d)
    def chance(self,x):
        return float(1./(1.+np.exp(-np.dot(x[:self.d],self.w))))
    def fit(self,cases):
        # Constants d_old do not enter the optimizer. Every task has unit statistical weight.
        n=len(cases);k=max((len(r.y) for r in cases),default=0)
        if not k:return
        X=np.zeros((n,k,self.d));D=np.zeros((n,k));M=np.zeros((n,k))
        for i,row in enumerate(cases):
            l=len(row.y)
            if l:
                X[i,:l]=row.X[:,:self.d];D[i,:l]=row.y-row.old;M[i,:l]=1.
        xx,dd,mm=map(torch.from_numpy,(X,D,M))
        w=torch.tensor(self.w,dtype=torch.float64,requires_grad=True)
        opt=torch.optim.LBFGS([w],lr=1.,max_iter=32,line_search_fn="strong_wolfe",
                              tolerance_grad=1.e-8,tolerance_change=1.e-11)
        def loss():
            opt.zero_grad(set_to_none=True)
            prob=torch.sigmoid(xx@w)*mm
            surv=torch.cumprod(torch.cat((torch.ones_like(prob[:,:1]),1-prob[:,:-1]),dim=1),dim=1)
            v=0.5*w.square().sum()-(surv*prob*dd).sum()
            v.backward();return v
        opt.step(loss);self.w=w.detach().numpy().copy()

class TimedPlan:
    """Streaming: sees only the reached prefix. If no advance, actually fall back to the old clock."""
    def __init__(self,prior,mode,role,seed,heads,announce=None):
        self.prior,self.mode,self.role,self.seed,self.heads=prior,mode,role,seed,heads
        self.announce=announce;self.A=None;self.closed=False;self.early=[];self.old=None;self.pick=None
    def inform(self,name,**v):
        if self.announce:self.announce(name,**v)
    def decide(self,f,h,mode=None):
        if self.closed:return None,None
        _,prior=self.prior.decide(f,h)
        a0=f.now.action;t=f.now.tick;b=prior["proposal"]
        if self.A is None:
            self.A=int(b);self.inform("bind",t=t,b=a0,A=self.A)
        A=self.A
        old=prior["value"]>1.e-12 if self.mode=="positive" else len(h)==int(self.mode[-1])
        item=dict(t=t,b=a0,A=A,ord=len(h),visible=f.now.current,old_score=prior["value"],local=b)
        if old:
            self.closed=True;self.old=(f,A);self.inform("old_slot",**item)
            act=b if self.role=="local_old" else A
            if self.role!="scan" and act!=a0:self.pick=(t,act,"old");return act,dict(at="old",A=act)
            return None,None
        if a0==A:return None,None
        probs=self.prior.view(f,h,A)[1]
        feat=features(f,h,A,probs)
        self.early.append((f,A,feat))
        if self.role=="scan":
            self.inform("offer",**item,phi=feat.tolist(),prior_ticks=[s.now.tick for s in h])
            return None,None
        if self.role in ("old","local_old"):return None,None
        s=(1. if self.role=="first" else .5 if self.role=="neutral" else self.heads[self.role].chance(feat))
        u=coin(self.seed,f.now.root,t)
        take=u<s
        if take:self.closed=True;self.pick=(t,A,"early")
        return (A if take else None),dict(at="early",A=A,q=s,u=u,take=take)
