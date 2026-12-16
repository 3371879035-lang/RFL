"""Test whether a fact is portable to another actually encountered decision."""
from dataclasses import dataclass
from functools import cached_property
from math import exp,log

import numpy as np

from rfl_prospective_unknown_v323 import ACTIONS,DIRECTION,K,Read,Want,conditional,possible
from rfl_post_feedback_pairs_v322 import GAIN,LOSS,TRADE

ARMS=("transfer","local","coverage")
MODES=(*ARMS,"pooled")
DISCOUNT=.2


def edge(s,b):
    return (s.action,b,s.current[-1])


def x(s):
    return (*s.past,*s.current)


@dataclass(frozen=True)
class Scope:
    axis:int
    span:float
    cv_gain:float
    receipts:int


def banded(gaps,h):
    return np.where(gaps<=h,1.,DISCOUNT)


def scope_for(rows):
    """Look for a relative, reusable boundary using only different, observed task roots."""
    # The first observed matched pair at each root supplies at most one vote for a scope.
    roots={}
    for f in rows:
        roots.setdefault(f.site.root,f)
    examples=tuple(roots.values())
    if len(examples)<6:
        return None
    truth=np.array([f.base for f in examples])
    y=np.array([f.result for f in examples])
    sign=DIRECTION[truth,y]
    conflict=(truth[:,None]==truth)&(sign[:,None]*sign<0)
    if not conflict.any():
        return None
    z=np.array([x(f.site) for f in examples])
    d=np.abs(z[:,None,:]-z[None,:,:])
    scale=np.maximum(1,np.ptp(z,axis=0))
    k=len(examples[0].site.past)
    geom=((d[:,:,:k]/scale[:k]).mean(axis=2)+(d[:,:,k:]/scale[k:]).mean(axis=2))/2
    own=np.eye(len(examples),dtype=bool)
    same=(truth[:,None]==truth)&~own
    hits=(y[:,None]==y)&same
    # Scores are conditional on the actual first outcome; it is not a feature available at play.
    prior=(y==truth)+1/int(possible(examples[0].site.current[-1]).sum())
    w=(1+geom)**-2*same
    def score(z):
        return float(np.log(((z*hits).sum(axis=1)+prior)/(z.sum(axis=1)+2)).sum())
    base=score(w)
    best=None
    maximum=base
    for f in range(z.shape[1]):
        sample=np.unique(d[:,:,f][conflict])
        pos=sample[sample>0]
        if not len(pos):
            continue
        for b in np.unique(np.r_[0.,np.quantile(pos,(.25,.5,.75))]):
            g=score(w*banded(d[:,:,f],b))
            if g>maximum+1e-12:
                maximum=g
                best=Scope(f,float(b),g-base,len(examples))
    return best


def initial_scopes(facts):
    by={}
    for r in facts:
        s=r.site
        by.setdefault(edge(s,r.trial),[]).append(r)
    return {k:h for k,f in by.items() if (h:=scope_for(f)) is not None}


class Bank:
    def __init__(self,rows):
        self.rows=tuple(rows)
        self.z=np.array([x(r.site) for r in rows])
        self.labels=np.array([4*r.base+r.result for r in rows],dtype=int)
        self.width=np.maximum(1,np.ptp(self.z,axis=0))

    def at(self,s,scope):
        delta=np.abs(self.z-x(s))
        k=len(s.past)
        q=delta/self.width
        d=(q[:,:k].mean(axis=1)+q[:,k:].mean(axis=1))/2
        roots=set()
        ids=[]
        for j in np.argsort(d,kind="stable"):
            root=self.rows[j].site.root
            if root not in roots and root!=s.root:
                ids.append(j)
                roots.add(root)
        labels=self.labels[ids]
        near=(1+d[ids])**-2
        away=np.ones(len(ids))
        donor=None
        if scope is not None:
            weak=banded(delta[ids,scope.axis],scope.span)
            near*=weak
            away*=weak
            donor=next((self.rows[j] for j,v in zip(ids,weak,strict=True)
                        if v==DISCOUNT and self.rows[j].base!=self.rows[j].result),None)
        def matrix(v,w):
            return np.bincount(v,weights=w,minlength=16).reshape(4,4)
        return matrix(labels[:K],near[:K]),matrix(labels[K:],away[K:]),min(K,len(ids)),donor


@dataclass(frozen=True)
class Forecast:
    base:float
    relative:float
    mean:float
    local:int
    donor:object
    weight:float
    scope:Scope|None


def chance(logodds):
    return 1/(1+exp(-max(-40.,min(40.,logodds))))


class Book:
    def __init__(self,visits=(),facts=(),scopes=None,odds=()):
        self.visits=tuple(visits)
        self.facts={(r.site.root,r.site.tick,r.trial):r for r in facts}
        self.scopes=initial_scopes(self.facts.values()) if scopes is None else scopes
        self.odds=dict(odds)

    @cached_property
    def view(self):
        return Transfer(self.visits,tuple(self.facts.values()),self.scopes,dict(self.odds))

    def hear(self,f):
        key=edge(f.site,f.trial)
        _,p,pooled,relative=self.view.law(f.site,f.trial)
        before=self.view.weight(key)
        lr=log(relative[f.base,f.result])-log(pooled[f.base,f.result])
        self.odds[key]=self.odds.get(key,0.)+lr
        self.facts[f.site.root,f.site.tick,f.trial]=f
        self.__dict__.pop("view",None)
        return before,self.view.weight(key),lr


class Transfer:
    def __init__(self,visits,facts,scopes,odds):
        self.visits,self.facts=visits,facts
        self.scopes,self.odds=scopes,odds
        self.background=Read(visits,())
        a={}
        for r in facts:
            a.setdefault(edge(r.site,r.trial),[]).append(r)
        self.groups={k:Bank(z) for k,z in a.items()}
        self.cache={}

    def weight(self,k):
        return chance(self.odds.get(k,0.)) if k in self.scopes else 0.

    def law(self,s,b):
        lookup=(s,b)
        if lookup not in self.cache:
            k=edge(s,b)
            p=self.background.nominal(s,s.root)
            bank=self.groups.get(k)
            scope=self.scopes.get(k)
            def read(h):
                if bank is None:
                    n=np.zeros((4,4)); tail=n.copy(); nobs=0; ref=None
                else:
                    n,tail,nobs,ref=bank.at(s,h)
                a=conditional(n,tail,s.current[-1],False)
                q=a/np.maximum(a.sum(axis=1),1e-12)[:,None]
                return q,float((p[:,None]*q*DIRECTION).sum()),nobs,ref
            q0,v0,count,_=read(None)
            q1,v1,_,d=read(scope) if scope is not None else (q0,v0,count,None)
            a=self.weight(k)
            self.cache[lookup]=(Forecast(v0,v1,(1-a)*v0+a*v1,count,d,a,scope),p,q0,q1)
        return self.cache[lookup]

    def choose(self,s,pooled=False):
        r=[(self.law(s,b)[0],b) for b in ACTIONS if b!=s.action]
        vals=[(v.base if pooled else v.mean,b) for v,b in r]
        score,b=max(vals,key=lambda a:(round(a[0],12),-a[1]))
        return b if score>1.e-12 else s.action

    def want(self,s):
        b=self.choose(s)
        a=self.choose(s,True)
        if b!=s.action:
            return Want(s,b,"both" if a==b else "relative")
        return Want(s,a,"pooled") if a!=s.action else None

    def opponent(self,s,b):
        return max(0.,*(self.law(s,k)[0].mean for k in ACTIONS if k not in (s.action,b)))


@dataclass(frozen=True)
class Inquiry:
    want:Want
    future:float
    local:float
    recipients:int
    disagreement:bool
    scope:Scope|None
    donor:object
    support:int


def opportunities(view,wants):
    by={}
    for w in wants:
        f,p,q0,q1=view.law(w.site,w.trial)
        limit=view.opponent(w.site,w.trial)
        by.setdefault(edge(w.site,w.trial),[]).append((w,f,p,q0,q1,limit))
    scored=[]
    for key,group in by.items():
        for w,f,p,q0,q1,limit in group:
            a=f.weight
            mix=(1-a)*q0+a*q1
            mass=p[:,None]*mix
            post=a*q1/np.maximum(mix,1e-12)
            def delta(y,k):
                change=np.maximum(k,(1-post)*y.base+post*y.relative)
                return max(0.,float((mass*change).sum())-max(k,y.mean))
            own=delta(f,limit)
            relevant=[(y,k) for r,y,_,_,_,k in group if r.site.root!=w.site.root
                      and min(y.base,y.relative)<=k<max(y.base,y.relative)]
            future=sum(delta(y,k) for y,k in relevant)
            scored.append(Inquiry(w,future,own,len(relevant),min(f.base,f.relative)<=limit<max(f.base,f.relative),
                                  f.scope,f.donor,f.local))
    return tuple(scored)


def allocate(view,wants,n):
    allq=opportunities(view,wants)
    common=lambda r:(-r.support,r.disagreement)
    a=sorted(allq,key=lambda r:(round(r.future,13),r.recipients,round(r.local,13),*common(r)),reverse=True)
    b=sorted(allq,key=lambda r:(round(r.local,13),r.disagreement,*common(r)),reverse=True)
    pending=list(allq)
    c=[]
    seen={}
    for _ in range(min(len(allq),n)):
        def score(q):
            k=edge(q.want.site,q.want.trial)
            return (q.support+seen.get(k,0),q.support)
        q=min(pending,key=score)
        k=edge(q.want.site,q.want.trial)
        seen[k]=seen.get(k,0)+1
        c.append(q)
        pending.remove(q)
    return dict(transfer=tuple(a[:n]),local=tuple(b[:n]),coverage=tuple(c))

