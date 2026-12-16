
"""Competing observed-context explanations and matched real question selection."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import exp, fsum, lgamma, log

import numpy as np

from rfl_own_choice_feedback_v328 import ACTIONS, Book as Common, Fact, Frame, Question

ALPHA=(2.,1.,1.)
PRIOR=tuple(x/sum(ALPHA) for x in ALPHA)


def outcome(f):
    return 1 if f.direction>0 else 2 if f.direction<0 else 0


def direction(prob):
    return prob[1]-prob[2]


def now(q):
    return q.frame.now.current


def history(q):
    a,s=q.frame.origin,q.frame.now
    return (*a.current,*a.past,*s.past,s.tick-a.tick)


@lru_cache(maxsize=4096)
def evidence(n):
    return (lgamma(sum(ALPHA))-lgamma(sum(ALPHA)+sum(n))
            +fsum(lgamma(a+b)-lgamma(a) for a,b in zip(ALPHA,n,strict=True)))


def probs(counts):
    u=np.array(counts)+ALPHA
    return u/u.sum()


def mixture(logs):
    m=max(logs)
    w=np.exp(np.array(logs)-m)
    return w/w.sum(),float(m+log(w.sum()))


class Cuts:
    """Equivalent explanations share weight, but their future reads stay distinct."""
    def __init__(self,x,y,constant):
        n=np.bincount(y,minlength=3)
        groups=defaultdict(list)
        for j,column in enumerate(x.T):
            levels=np.unique(column)
            for mid in (levels[:-1]+levels[1:])/2:
                left=column<mid
                part=tuple(bool(a) for a in (left if left[0] else ~left))
                u=np.bincount(y[left],minlength=3)
                v=n-u
                groups[part].append((j,mid,u,v,evidence(tuple(u))+evidence(tuple(v))))
        self.nsplits=len(groups)
        logits=[]
        if constant:
            logits=[evidence(tuple(n))+(log(.5) if groups else 0.)]
        self.constant=probs(n) if constant else None
        conditions=[]
        for same in groups.values():
            prior=log((.5 if constant else 1.)/len(groups)/len(same))
            for j,m,u,v,p in same:
                conditions.append((j,m,probs(u),probs(v)))
                logits.append(p+prior)
        self.weight,self.log_evidence=mixture(logits) if logits else (None,None)
        offset=int(constant)
        self.heads=self.weight[offset:] if conditions else None
        if conditions:
            self.columns=np.array([c[0] for c in conditions])
            self.edges=np.array([c[1] for c in conditions])
            self.low=np.array([c[2] for c in conditions])
            self.high=np.array([c[3] for c in conditions])

    def read(self,x):
        y=self.weight[0]*self.constant if self.constant is not None else np.zeros(3)
        if self.heads is not None:
            z=np.array(x)[self.columns]<self.edges
            y=y+self.heads@np.where(z[:,None],self.low,self.high)
        return y


class Fit:
    def __init__(self,rows):
        self.count=len(rows)
        y=np.array([outcome(f) for f in rows],dtype=int)
        self.live=Cuts(np.array([now(f.q) for f in rows],dtype=float),y,True)
        self.past=Cuts(np.array([history(f.q) for f in rows],dtype=float),y,False)
        if self.past.weight is not None:
            w,_=mixture([self.live.log_evidence,self.past.log_evidence])
            self.weight=float(w[1])
        else:
            self.weight=0.

    def predictions(self,q):
        a=self.live.read(now(q))
        b=(1-self.weight)*a+self.weight*self.past.read(history(q)) if self.weight else a
        return tuple(a.tolist()),tuple(b.tolist())


class Book:
    def __init__(self,common,results=()):
        self.common=common
        self.results=tuple(results)
        g=defaultdict(list)
        for f in self.results:
            g[f.q.key,f.native].append(f)
        self.fits={k:Fit(v) for k,v in g.items()}
        self._cache={}
        self._decisions={}

    def predictive(self,q,z):
        key=q,z
        if key not in self._cache:
            f=self.fits.get((q.key,z))
            if f:
                a,b=f.predictions(q)
                self._cache[key]=(a,b,f.count,f.weight)
            else:
                self._cache[key]=(PRIOR,PRIOR,0,0.)
        return self._cache[key]

    def wide(self,frame,b,mode):
        q=Question(frame,b)
        before=self.common.read(q)
        if mode=="base":
            return before.revised,0,0.
        p=self.common.reference(frame)
        out,support,weight=0.,0,0.
        for r,pr in enumerate(p):
            a,m,n,w=self.predictive(q,r)
            frac=n/(n+2.)
            s=direction(a if mode=="flat" else m)
            out+=pr*((1.-frac)*before.revised+frac*s)
            support+=n
            weight+=pr*frac*w
        return float(out),support,float(weight)

    def decide(self,frame,mode):
        if (frame,mode) not in self._decisions:
            possible={b:self.wide(frame,b,mode) for b in ACTIONS if b!=frame.now.action}
            b=max(possible,key=lambda j:(round(possible[j][0],12),-j))
            v,n,w=possible[b]
            self._decisions[frame,mode]=(b if v>1e-12 else None,
                                         dict(proposal=b,value=v,observed=n,history_weight=w))
        return self._decisions[frame,mode]


@dataclass(frozen=True)
class Offer:
    q: Question
    native: int

    @property
    def key(self):
        return self.q.key,self.q.frame.now.tick,self.native

    @property
    def root(self):
        return self.q.frame.now.root


@dataclass(frozen=True)
class Pair:
    a: Offer
    b: Offer
    present_gap: float
    history_gap: float


def nearest_pairs(offers):
    groups=defaultdict(list)
    for o in offers:
        groups[o.key].append(o)
    if not offers:
        return ()
    xm=np.maximum(np.ptp(np.array([now(o.q) for o in offers]),axis=0),1.)
    hm=np.maximum(np.ptp(np.array([history(o.q) for o in offers]),axis=0),1.)
    out=[]
    for rs in groups.values():
        sites=np.array([now(r.q) for r in rs])
        minimum=np.full(len(rs),np.inf)
        distances={}
        for i,j in combinations(range(len(rs)),2):
            if rs[i].root==rs[j].root:
                continue
            d=round(float((np.abs(sites[i]-sites[j])/xm).mean()),12)
            minimum[i]=min(d,minimum[i])
            minimum[j]=min(d,minimum[j])
            distances[i,j]=d
        for (i,j),d in distances.items():
            if d>max(minimum[i],minimum[j]):
                continue
            a,b=rs[i],rs[j]
            h=float((np.abs(np.array(history(a.q))-history(b.q))/hm).mean())
            out.append(Pair(a,b,d,h))
    return tuple(out)


def choose(pairs,book,mode,used):
    choice=None
    for p in pairs:
        if p.a.root in used or p.b.root in used:
            continue
        x,h,s0,w0=book.predictive(p.a.q,p.a.native)
        y,j,s1,w1=book.predictive(p.b.q,p.b.native)
        dx,dy=direction(x),direction(y)
        dh,dj=direction(h),direction(j)
        cross=(dx>0)==(dy>0) and dh*dj<0
        difference=.5*sum(abs(a*b-c*d) for a,c in zip(x,h,strict=True) for b,d in zip(y,j,strict=True))
        if mode=="active":
            s=(cross,round(difference/(1.+p.present_gap),12),
               round(p.history_gap/(1.+p.present_gap),12),-s0)
        else:
            s=(-s0,-p.present_gap)
        if choice is None or s>choice[0]:
            choice=s,p,dict(cross=cross,present_gap=p.present_gap,history_gap=p.history_gap,
                            predictive_distance=difference,pre=((x,h,s0,w0),(y,j,s1,w1)))
    return None if choice is None else choice[1:]
