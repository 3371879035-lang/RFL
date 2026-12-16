"""A missing matched outcome is a live question, not an observation of no effect."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from rfl_post_feedback_pairs_v322 import ACTIONS,GAIN,LOSS,TRADE,Site,Visit,Fact,K

DIRECTION=GAIN.astype(float)-LOSS-TRADE
MODES=("targeted","coverage","diagonal","no_answer")


def possible(mask):
    return np.array([not (k&~mask) for k in ACTIONS],dtype=bool)


class Index:
    def __init__(self,sites,y):
        self.roots=np.array([s.root for s in sites])
        self.past=np.array([s.past for s in sites])
        self.now=np.array([s.current for s in sites])
        self.y=np.array(y,dtype=int)
        if sites:
            self.scale_p=np.maximum(np.ptp(self.past,axis=0),1)
            self.scale_n=np.maximum(np.ptp(self.now,axis=0),1)

    def examples(self,s,exclude):
        if not len(self.roots):
            return self.y,self.y.astype(float),0
        dist=((np.abs(self.past-s.past)/self.scale_p).mean(axis=1)
              +(np.abs(self.now-s.current)/self.scale_n).mean(axis=1))/2
        prev={exclude}
        ids=[]
        for i in np.argsort(dist,kind="stable"):
            u=int(self.roots[i])
            if u not in prev:
                ids.append(i)
                prev.add(u)
        return self.y[ids],(1+dist[ids])**-2,min(K,len(ids))


def conditional(local,far,mask,diagonal):
    """Every actual root enters at most one of the local and background counts."""
    d=np.diag(possible(mask).astype(float))
    if diagonal:
        return local+2*d
    feasible=possible(mask)
    base=far+.5*feasible[None,:]
    borrowed=base/base.sum(axis=1)[:,None]
    return local+d+borrowed*feasible[:,None]


@dataclass(frozen=True)
class Estimate:
    trial:int
    direction:float
    gain:float
    loss:float
    trade:float
    prior_harm:float
    missing:float
    local:int
    healthy_pairs:int


@dataclass(frozen=True)
class Want:
    site:Site
    trial:int
    reason:str


@dataclass(frozen=True)
class Question:
    want:Want
    info:float
    missing:float
    local:int
    boundary:bool
    estimate:Estimate


class Model:
    def __init__(self,visits=(),facts=()):
        self.visits={(r.site.root,r.site.tick):r for r in visits}
        self.facts={(r.site.root,r.site.tick,r.trial):r for r in facts}

    def learn(self,visits):
        for r in visits:
            self.visits[r.site.root,r.site.tick]=r
        self.__dict__.pop("view",None)

    def hear(self,f):
        self.facts[f.site.root,f.site.tick,f.trial]=f
        self.__dict__.pop("view",None)

    @cached_property
    def view(self):
        return Read(tuple(self.visits.values()),tuple(self.facts.values()))


class Read:
    def __init__(self,visits,facts):
        self.visits,self.facts=visits,facts
        self.nom={}
        self.pair={}
        v,p={},{}
        for r in visits:
            s=r.site
            v.setdefault((s.action,s.current[-1]),[]).append(r)
        for r in facts:
            s=r.site
            p.setdefault((s.action,r.trial,s.current[-1]),[]).append(r)
        for k,rows in v.items():
            self.nom[k]=Index([r.site for r in rows],[r.result for r in rows])
        for k,rows in p.items():
            self.pair[k]=Index([r.site for r in rows],[4*r.base+r.result for r in rows])
        self.cache={}
        self.buffer={}

    def rows(self,s,b,skip=None):
        k=(s.past,s.current,s.action,b,skip)
        if k not in self.buffer:
            hit=self.pair.get((s.action,b,s.current[-1]))
            n=np.zeros((4,4)); far=n.copy(); healthy=nel=0
            if hit:
                y,w,nel=hit.examples(s,skip)
                n=np.bincount(y[:nel],weights=w[:nel],minlength=16).reshape(4,4)
                # The wider prior gets distinct remaining real roots, not the same data twice.
                far=np.bincount(y[nel:],minlength=16).reshape(4,4)
                healthy=int((y[:nel]//4==3).sum())
            self.buffer[k]=(n,far,nel,healthy)
        return self.buffer[k]

    def nominal(self,s,skip=None):
        k=(s.past,s.current,s.action,skip)
        if k not in self.cache:
            n=.5*possible(s.current[-1])
            hit=self.nom.get((s.action,s.current[-1]))
            if hit:
                y,w,m=hit.examples(s,skip)
                n=n+np.bincount(y[:m],weights=w[:m],minlength=4)
            self.cache[k]=n/n.sum()
        return self.cache[k]

    def law(self,s,b,diagonal=False,skip=None):
        p=self.nominal(s,skip)
        n,wide,c,h=self.rows(s,b,skip)
        counts=conditional(n,wide,s.current[-1],diagonal)
        den=counts.sum(axis=1)
        q=counts/np.maximum(den,1e-12)[:,None]
        j=p[:,None]*q
        e=Estimate(b,float((j*DIRECTION).sum()),float(j[GAIN].sum()),
                   float(j[LOSS].sum()),float(j[TRADE].sum()),float(q[3,:3].sum()),
                   float(p[n.sum(axis=1)==0].sum()),c,h)
        return e,p,q,den

    def choose(self,s,diagonal=False):
        e=tuple(self.law(s,b,diagonal)[0] for b in ACTIONS if b!=s.action)
        r=max(e,key=lambda a:(round(a.direction,12),-a.trial))
        return (r.trial if r.direction>1e-12 else s.action),e

    def want(self,s):
        b,_=self.choose(s)
        old,_=self.choose(s,True)
        if b!=s.action:
            return Want(s,b,"both" if old==b else "grounded")
        if old!=s.action:
            return Want(s,old,"diagonal")
        return None

    def ask(self,w,exclude=None):
        s,b=w.site,w.trial
        e,p,q,den=self.law(s,b,skip=exclude)
        nexts=[self.law(s,k,skip=exclude)[0].direction for k in ACTIONS if k not in (s.action,b)]
        m=max(0.,*nexts)
        means=(q*DIRECTION).sum(axis=1)
        revised=e.direction + (p/(den+1))[:,None]*(DIRECTION-means[:,None])
        prob=p[:,None]*q
        same=float((prob*np.maximum(m,revised)).sum())
        supported=revised[prob>0]
        return Question(w,max(0.,same-max(m,e.direction)),e.missing,e.local,
                        bool(supported.min()<=m<supported.max()),e)

    def at_failure(self,sites,order):
        def value(s,b):
            return self.ask(Want(s,b,"failure"),exclude=s.root)
        out=(value(s,b) for b in order for s in sites if b!=s.action)
        return max(out,key=priority)


def priority(q):
    return (q.boundary,round(q.info,13),round(q.missing,13),-q.local)


def allocate(view,wants,n):
    q=tuple(view.ask(w) for w in wants)
    active=tuple(sorted(q,key=priority,reverse=True)[:n])
    # Buy varied under-observed edges rather than making coverage a weak pure-random foil.
    remaining=list(q)
    seen={}
    cover=[]
    for _ in range(min(n,len(q))):
        def key(z):
            s=z.want.site
            k=(s.action,z.want.trial,s.current[-1])
            return z.local+seen.get(k,0),-z.missing
        z=min(remaining,key=key)
        s=z.want.site
        k=s.action,z.want.trial,s.current[-1]
        seen[k]=seen.get(k,0)+1
        remaining.remove(z)
        cover.append(z)
    return dict(targeted=active,coverage=tuple(cover))

