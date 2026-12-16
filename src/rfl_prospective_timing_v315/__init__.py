"""Pre-action risk from natural feedback; timing from real, possibly partial whole traces."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from random import Random

import numpy as np

from rfl_fact_policy_choice_v312 import Fact,FrameDesign


BASE,NOW,WAIT=0,1,2
METHODS=("global","state","risk")
DIM=11


@dataclass(frozen=True)
class Point:
    root: int
    x: tuple
    action: int
    lost: bool


def experience(row):
    out=[]
    for step in row["trace"]:
        at=step["at"]
        x=tuple(at["x"])
        lost=int(step["missed"])+2*int(step["damaged"])
        out.append(Point(row["case"],x,at["action"],bool(x[-1]&lost)))
    return out


class Risk:
    def __init__(self,rows,n):
        self.n=n
        self.rows=tuple(rows)
        groups=defaultdict(list)
        for r in self.rows:
            groups[r.action,r.x[-1]].append(r)
        self.data={}
        for k,items in groups.items():
            x=np.asarray([r.x[:-1] for r in items],dtype=float)
            self.data[k]=(x,np.maximum(1,np.ptp(x,axis=0)),
                          tuple(r.root for r in items),tuple(r.lost for r in items))
        self.cache={}

    def read(self,x,a,exclude=None):
        key=(tuple(x),a,exclude)
        if key in self.cache:
            return self.cache[key]
        q=self.data.get((a,x[-1]))
        if q is None:
            return 500
        frame,scale,roots,loss=q
        d=np.abs(frame-np.asarray(x[:-1]))@np.reciprocal(scale)
        seen={exclude}
        mass,p=2.,1.
        for j in np.argsort(d,kind="stable"):
            r=roots[j]
            if r not in seen:
                w=1/(1+float(d[j]))
                seen.add(r)
                mass+=w
                p+=w*loss[j]
                if len(seen)>self.n:
                    break
        v=round(1000*p/mass)
        self.cache[key]=v
        return v


@dataclass(frozen=True)
class Case:
    root: int
    x: tuple
    original: int
    candidate: int
    results: tuple

    def possible(self):
        a,b,w=self.results
        return w is None and (a!=3 or b!=3) and bool(self.x[-1]&((3^a)|(3^b)))

    def view(self,risk=None,exclude=None):
        x=(*self.x,self.original,self.candidate)
        return x if risk is None else (*x,risk.read(self.x,self.original,exclude))

    def evidence(self,method,risk):
        x=() if method=="global" else self.view(risk if method=="risk" else None,self.root)
        return Fact(self.root,x,self.results)


def learn(cases,risk,conf,modes=METHODS):
    p,info={},{}
    for m in modes:
        rows=tuple(q.evidence(m,risk) for q in cases)
        # With no axes the all-data V312 readout is its exact best fixed route.
        if rows and m=="global":
            rows=tuple(Fact(q.root,(0,),q.outcomes) for q in rows)
        table=FrameDesign(rows,3,conf["folds"],conf["map_sweeps"])
        p[m],info[m]=table.read("all")
    return p,info


def ask(cases,pool,risk,conf,seed):
    ordered=list(pool)
    if not ordered:
        return None
    reads,_=learn(cases,risk,conf,("state","risk"))
    seen=Counter(q.results[:2] for q in cases if q.results[2] is not None)
    Random(seed).shuffle(ordered)

    def reads_on(q):
        return (reads["state"].read(q.view()),reads["risk"].read(q.view(risk,q.root)))

    def priority(q):
        a,b=reads_on(q)
        return a!=b,q.results[0]!=q.results[1],-seen[q.results[:2]]

    q=max(ordered,key=priority)
    return q,reads_on(q)
