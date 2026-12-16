"""Small, revisable applicability hypotheses from conflicting real outcomes."""
from collections import defaultdict
from dataclasses import dataclass
from math import exp,log
from random import Random

from rfl_recurrence import subset_value
from rfl_unoffered_actions_v314 import ACTIONS


def key(frame,b):
    return (*frame[9:11],b)


def ll(c):
    return sum(n*log(n/(sum(c)+2)) for n in c if n)


def positive(c):
    return c[2]>c[0]


def probability(c):
    return tuple((1+n)/(3+sum(c)) for n in c)


@dataclass(frozen=True)
class Theory:
    axis: int | None
    bound: int
    left: tuple
    right: tuple
    score: float

    def read(self,x):
        return probability(self.left if self.axis is None or 2*x[self.axis]<=self.bound else self.right)


def theories(rows):
    y=[1+subset_value(r.before,r.after) for r in rows]
    counts=tuple(y.count(i) for i in range(3))
    base=Theory(None,0,counts,counts,ll(counts))
    if not counts[0] or not counts[2]:
        return (base,)
    n=len(rows)
    choices={}
    all_mask=(1<<n)-1
    for a in range(len(rows[0].frame)):
        idx=sorted(range(n),key=lambda i:rows[i].frame[a])
        left=[0,0,0]
        right=list(counts)
        mask=0
        for i,j in zip(idx,idx[1:]):
            mask|=1<<i
            left[y[i]]+=1
            right[y[i]]-=1
            x,u=rows[i].frame[a],rows[j].frame[a]
            if x==u or positive(left)==positive(right):
                continue
            score=ll(left)+ll(right)
            if score<base.score-.5:
                continue
            sig=min(mask,all_mask^mask)
            if sig not in choices:
                choices[sig]=Theory(a,x+u,tuple(left),tuple(right),score)
    top=sorted(choices.values(),key=lambda q:(-q.score,q.axis,q.bound))[:2]
    return (base,*top)


@dataclass(frozen=True)
class Reading:
    splits: tuple
    signs: tuple
    value: float
    info: float
    samples: int

    @property
    def disagreement(self):
        return any(self.signs) and not all(self.signs)


class ScopeReader:
    def __init__(self,rows):
        self.by_key=defaultdict(dict)
        self.cache={}
        for r in rows:
            self.add(r)

    @property
    def rows(self):
        return tuple(r for group in self.by_key.values() for r in group.values())

    def add(self,r):
        k=key(r.frame,r.action)
        # One actually observed outcome per root for this combination.
        if r.root not in self.by_key[k]:
            self.by_key[k][r.root]=r
            self.cache.pop(k,None)

    def hypotheses(self,x,b):
        k=key(x,b)
        if k not in self.cache:
            self.cache[k]=theories(tuple(self.by_key.get(k,{}).values()))
        return self.cache[k]

    def read(self,x,b):
        hs=self.hypotheses(x,b)
        p=[h.read(x) for h in hs]
        m=max(h.score for h in hs)
        z=[exp(h.score-m) for h in hs]
        w=[v/sum(z) for v in z]
        g=tuple(sum(u*q[j] for u,q in zip(w,p,strict=True)) for j in range(3))
        info=sum(u*sum(v*log(v/q) for v,q in zip(t,g,strict=True)) for u,t in zip(w,p,strict=True))
        return Reading(tuple((h.axis,h.bound) for h in hs),tuple(q[2]>q[0] for q in p),
                       g[2]-g[0],info,len(self.by_key.get(key(x,b),{})))

    def choose(self,x):
        orig,old=x[9:11]
        v,_,b=max((self.read(x,b).value,b==old,b) for b in ACTIONS if b!=orig)
        return b if v>0 else None


def question(model,pool,seed,active):
    # Every request is on the same shared B/old evidence pool; choose root as well as action.
    options=[(q,b) for q in pool for b in ACTIONS if b not in q.frame[9:11]]
    Random(seed).shuffle(options)
    def rank(f):
        q,b=f
        x=q.view("feedback")
        if not active:
            return -len(model.by_key.get(key(x,b),{}))
        z=model.read(x,b)
        return z.disagreement,round(z.info,12) if z.disagreement else 0.,-z.samples
    q,b=max(options,key=rank)
    return q,b,model.read(q.view("feedback"),b)
