
"""Learn from factual experiments and from errors on one's own selected choices."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from rfl_reopen_on_evidence_v327 import ACTIONS, Frame, Question, Site, label, DIRECTION


@dataclass(frozen=True)
class Fact:
    q: Question
    native: int
    changed: int
    steps: tuple

    @property
    def direction(self):
        return float(DIRECTION[label(self.changed,self.native)])


@dataclass(frozen=True)
class Own:
    fact: Fact
    raw: float
    performed: float


def features(q):
    return (*q.frame.clock(),*q.frame.event())


class Neighborhood:
    def __init__(self, records):
        self.x=np.array([features(r.q) for r in records],dtype=float)
        self.width=np.maximum(np.ptp(self.x,axis=0),1.)
        sizes=Counter(r.q.frame.now.root for r in records)
        self.scale=np.array([1./sizes[r.q.frame.now.root] for r in records])
        self.depths=Counter(r.q.frame.now.tick for r in records)
        self.roots=len(sizes)
        self.native=np.array([r.native for r in records])
        self.direction=np.array([r.direction for r in records])

    def weights(self,q):
        d=(np.abs(self.x-features(q))/self.width).mean(axis=1)
        return self.scale/(1.+d)**2

    def estimate(self,q,nominal):
        w=self.weights(q)
        m=np.bincount(self.native,weights=w*self.direction,minlength=4)
        n=np.bincount(self.native,weights=w,minlength=4)
        return float(nominal@(m/(2.+n)))


class Error:
    def __init__(self, rows):
        self.match=Neighborhood([r.fact for r in rows])
        self.raw=np.array([r.raw for r in rows])
        self.error=self.match.direction-self.raw

    def offset(self,q,now):
        w=self.match.weights(q)/(1.+np.abs(self.raw-now))
        return float((w@self.error)/(2.+w.sum()))


def index(rows):
    by=defaultdict(list)
    for r in rows:
        by[r.q.key].append(r)
    return {k:Neighborhood(v) for k,v in by.items()}


@dataclass(frozen=True)
class Reading:
    base: float
    pooled: float
    revised: float
    known: int
    own: int
    at_tick: int

    def score(self,mode):
        return self.base if mode=="raw" else self.pooled if mode=="pooled" else self.revised


class Book:
    def __init__(self, nominals, tried=(), own=()):
        self.nominal={k:tuple(v) for k,v in nominals.items()}
        self.tried=tuple(tried)
        self.own=tuple(own)
        self.base=index(self.tried)
        self.pool=index((*self.tried,*(r.fact for r in self.own)))
        by=defaultdict(list)
        for r in self.own:
            by[r.fact.q.key].append(r)
        self.errors={k:Error(v) for k,v in by.items()}
        self._cache={}
        self._ref={}

    def reference(self,frame):
        k=frame.nominal
        if k not in self._ref:
            mask=frame.now.current[-1]
            a=np.array(self.nominal.get(k,(0,0,0,0)),dtype=float)
            a+=.5*np.array([not (j&~mask) for j in ACTIONS])
            self._ref[k]=a/a.sum()
        return self._ref[k]

    def read(self,q):
        if q not in self._cache:
            reference=self.reference(q.frame)
            p=self.base.get(q.key)
            f=self.pool.get(q.key)
            r=self.errors.get(q.key)
            raw=p.estimate(q,reference) if p else 0.
            pooled=f.estimate(q,reference) if f else 0.
            adjusted=raw+(r.offset(q,raw) if r else 0.)
            self._cache[q]=Reading(raw,pooled,max(-1.,min(1.,adjusted)),p.roots if p else 0,
                                   r.match.roots if r else 0,p.depths[q.frame.now.tick] if p else 0)
        return self._cache[q]

    def matrix(self,f):
        return {b:self.read(Question(f,b)) for b in ACTIONS if b!=f.now.action}

    def decide(self,f,mode):
        values=self.matrix(f)
        old=max(values,key=lambda b:(round(values[b].base,12),-b))
        if mode=="veto":
            proposal=old
            value=min(values[old].base,values[old].revised)
        else:
            proposal=max(values,key=lambda b:(round(values[b].score(mode),12),-b))
            value=values[proposal].score(mode)
        return (proposal if value>1e-12 else None),old,proposal,value,values

    def coverage(self,q):
        p=self.base.get(q.key)
        return (-(p.depths[q.frame.now.tick] if p else 0),-(p.roots if p else 0))

    def ask(self,previous, options, mode):
        a=self.read(previous)
        result=None
        for q in options:
            v=self.read(q)
            old=v.base-a.base
            revised=v.revised-a.revised
            reversal=old*revised<0
            difference=abs(old-revised)
            if mode=="active":
                score=(reversal,round(difference,12),round(revised,12),*self.coverage(q))
            else:
                score=self.coverage(q)
            if result is None or score>result[0]:
                result=(score,q,dict(plain=old,corrected=revised,reversal=reversal,
                                     support=v.known,observed_own=v.own))
        return None if result is None else result[1:]


def alternatives(previous, frames, order):
    here=previous.frame
    active=previous.action
    return {
        "action":tuple(Question(here,b) for b in order if b not in (active,here.now.action)),
        "time":tuple(Question(f,active) for f in frames
                     if f.now.tick!=here.now.tick and Question(f,active).key==previous.key)
    }
