"""Learn current action contrasts from paired world outcomes, not from a single-score reward."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

ACTIONS=(0,1,2,3)
GAIN=np.array([[bool(b&~a) and not bool(a&~b) for b in ACTIONS] for a in ACTIONS])
LOSS=GAIN.T
TRADE=np.array([[bool(a&~b) and bool(b&~a) for b in ACTIONS] for a in ACTIONS])
MODES=("paired","marginal","unadjusted","stale","coverage")
K=24
SHRINK=2.


@dataclass(frozen=True)
class Site:
    root: int
    tick: int
    past: tuple
    current: tuple
    action: int


@dataclass(frozen=True)
class Visit:
    site: Site
    result: int


@dataclass(frozen=True)
class Fact:
    site: Site
    trial: int
    base: int
    result: int
    bill: tuple


@dataclass(frozen=True)
class Reading:
    gain: float
    loss: float
    trade: float
    samples: int
    nominal: tuple

    @property
    def direction(self):
        return self.gain-self.loss-self.trade


def joint(p, counts):
    empirical=p[:,None]*counts/(SHRINK+counts.sum(axis=1))[:,None]
    diagonal=np.diag(p-empirical.sum(axis=1))
    return empirical,diagonal


def factor(m):
    mass=m.sum()
    return np.outer(m.sum(axis=1),m.sum(axis=0))/mass if mass>0 else m


def tables(p, n, mode):
    emp,prior=joint(p,n)
    return prior+(factor(emp) if mode=="marginal" else emp)


class Near:
    def __init__(self,sites,labels):
        self.roots=np.array([s.root for s in sites])
        self.past=np.array([s.past for s in sites])
        self.now=np.array([s.current for s in sites])
        self.labels=np.array(labels)
        if sites:
            self.wp=np.maximum(1,np.ptp(self.past,axis=0))
            self.wn=np.maximum(1,np.ptp(self.now,axis=0))

    def rows(self,s,stale,excluded):
        if not len(self.roots):
            return (),()
        d=(np.abs(self.past-s.past)/self.wp).mean(axis=1)
        if not stale:
            d=(d+(np.abs(self.now-s.current)/self.wn).mean(axis=1))/2
        keep=[]
        roots=set() if excluded is None else {excluded}
        for i in np.argsort(d,kind="stable"):
            r=int(self.roots[i])
            if r not in roots:
                roots.add(r)
                keep.append(i)
                if len(keep)==K:
                    break
        return self.labels[keep],(1+d[keep])**-2


class Memory:
    def __init__(self,visits=(),facts=()):
        self.visits={(r.site.root,r.site.tick):r for r in visits}
        self.facts={(r.site.root,r.site.tick,r.trial):r for r in facts}

    def learn(self,v):
        self.visits[v.site.root,v.site.tick]=v
        self.__dict__.pop("view",None)

    def hear(self,f):
        self.facts[f.site.root,f.site.tick,f.trial]=f
        self.__dict__.pop("view",None)

    @cached_property
    def view(self):
        return Reader(tuple(self.visits.values()),tuple(self.facts.values()))


class Reader:
    def __init__(self,visits,facts):
        self.visits=visits
        self.facts=facts
        self.by_action={}
        self.by_pair={}
        for a in ACTIONS:
            v=[k for k in visits if k.site.action==a]
            self.by_action[a]=Near([k.site for k in v],[k.result for k in v])
            for b in ACTIONS:
                if a!=b:
                    f=[k for k in facts if k.site.action==a and k.trial==b]
                    self.by_pair[a,b]=Near([k.site for k in f],[4*k.base+k.result for k in f])
        self.cache={}
        self.lookup={}

    def nominal(self,s,stale=False,exclude=None):
        k=(s.past,() if stale else s.current,s.action,exclude)
        if k not in self.lookup:
            y,w=self.by_action[s.action].rows(s,stale,exclude)
            n=np.bincount(y,weights=w,minlength=4) if len(y) else np.zeros(4)
            n=n+.5
            self.lookup[k]=n/n.sum()
        return self.lookup[k]

    def read(self,s,b,mode="paired",exclude=None):
        stale=mode=="stale"
        k=(s.past,() if stale else s.current,s.action,b,mode,exclude)
        if k not in self.cache:
            y,w=self.by_pair[s.action,b].rows(s,stale,exclude)
            n=(np.bincount(y,weights=w,minlength=16).reshape(4,4)
               if len(y) else np.zeros((4,4)))
            if mode=="unadjusted":
                z=n.sum(axis=1)+.5
                p=z/z.sum()
            else:
                p=self.nominal(s,stale,exclude)
            m=tables(p,n,mode)
            self.cache[k]=Reading(float(m[GAIN].sum()),float(m[LOSS].sum()),float(m[TRADE].sum()),
                                  len(y),tuple(map(float,p)))
        return self.cache[k]

    def choose(self,s,mode):
        rows={b:self.read(s,b,mode) for b in ACTIONS if b!=s.action}
        b=max(rows,key=lambda k:(round(rows[k].direction,12),-k))
        return (b if rows[b].direction>1e-12 else s.action),rows

    def question(self,sites,order,active):
        options=((s,b) for b in order for s in sites if b!=s.action)
        def rank(z):
            s,b=z
            p=self.read(s,b,exclude=s.root)
            if not active:
                return (-p.samples,)
            q=self.read(s,b,"marginal",exclude=s.root)
            change=(p.direction>1e-12)!=(q.direction>1e-12)
            return (change,round(abs(p.direction-q.direction),12) if change else 0.,-p.samples)
        s,b=max(options,key=rank)
        return s,b,self.read(s,b,exclude=s.root),self.read(s,b,"marginal",exclude=s.root)

