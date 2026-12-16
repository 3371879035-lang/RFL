"""Counterexample-directed experiments outside all current controller intents."""
from collections import defaultdict
from dataclasses import dataclass
from math import log
from random import Random

from rfl_revisable_policy_v313 import Fact,Question


ACTIONS=(0,1,2,3)
K=36


def response(r):
    return r["made"],r["heat"]-r["at"]["x"][1],int(r["missed"])+2*int(r["damaged"])


def category(x,y):
    a=(y[0]>x[0])-(y[0]<x[0])+1
    h=(y[1]>x[1])-(y[1]<x[1])+1
    return 4*(3*a+h)+y[2]


@dataclass(frozen=True)
class Position:
    root: int
    tick: int
    x: tuple
    acting: int
    allowed: tuple
    observed: tuple
    missing: int
    gap: int

    def to_query(self,b):
        return Question(self.root,self.tick,self.acting,b,(*self.x,self.acting,b),(),self.gap)


@dataclass(frozen=True)
class Pair:
    root: int
    x: tuple
    a: int
    b: int
    left: tuple
    right: tuple


def positions(row):
    missing=3^row["result"]
    tr=row["trace"]
    loss={g:next((t for t,z in enumerate(tr) if z[k]),len(tr)-1)
          for g,k in ((1,"missed"),(2,"damaged")) if missing&g}
    for t,(z,r) in enumerate(zip(tr,row["route"],strict=True)):
        x=z["at"]["x"]
        if r["pulses"] or (missing and not (missing&x[-1])):
            continue
        b=tuple(u for u in ACTIONS if u not in r["intents"])
        if b:
            gap=min((v-t for g,v in loss.items() if g&x[-1]),default=0)
            yield Position(row["case"],t,tuple(x),z["at"]["action"],b,response(z),missing,gap)


def note(row,seed):
    if row["result"]!=3:
        return None
    pool=tuple(positions(row))
    if pool:
        rng=Random(seed+row["case"])
        p=rng.choice(pool)
        return Fact(p.to_query(rng.choice(p.allowed)),3,None)
    return None


def sign_relevance(pos,k):
    if not (pos.missing & pos.observed[2]):
        return False
    loss=k%4
    return not (loss & ~pos.observed[2]) and bool(pos.observed[2]&pos.missing&~loss)


class Book:
    def __init__(self,history):
        self.data=defaultdict(list)
        for p in history:
            self.add(p)

    def add(self,p):
        self.data[p.a,p.b].append((p.x+p.left,category(p.left,p.right)))
        self.data[p.b,p.a].append((p.x+p.right,category(p.right,p.left)))

    def support(self,p,b):
        return len(self.data.get((p.acting,b),()))

    def forecasts(self,p,b,n,noise):
        records=self.data.get((p.acting,b),())
        if not records:
            return (1/K,)*K,(1/K,)*K
        q=p.x+p.observed
        scale=tuple(max(1,max(v)-min(v)) for v in zip(*(x for x,_ in records)))
        rows=sorted((sum(abs(a-b)/s for a,b,s in zip(q,x,scale,strict=True)),k)
                    for x,k in records)
        maxd=rows[min(n,len(rows))-1][0]
        global_counts,local_counts=[0.]*K,[0.]*K
        for d,k in rows:
            global_counts[k]+=1
            if d<=maxd:
                local_counts[k]+=1/(1+d)
        def smooth(c):
            z=sum(c)
            return tuple((1-noise)*v/z+noise/K for v in c)
        return smooth(global_counts),smooth(local_counts)


def experiment(book,p,trust,c,seed):
    w=c["switch_prior"]+(1-2*c["switch_prior"])*trust
    options=list(p.allowed)
    Random(seed).shuffle(options)

    def proposal(b):
        g,h=book.forecasts(p,b,c["neighbors"],c["forecast_noise"])
        m=tuple((1-w)*a+w*b for a,b in zip(g,h,strict=True))
        info=sum((1-w)*a*log(a/t)+w*b*log(b/t) for a,b,t in zip(g,h,m,strict=True))
        return dict(action=b,weight=w,global_p=g,local_p=h,information=info,
                    support=book.support(p,b),rescue=sum(v for k,v in enumerate(m) if sign_relevance(p,k)))
    return max(map(proposal,options),key=lambda a:(round(a["information"],12),a["rescue"],-a["support"]))


def coverage(book,p,seed):
    options=list(p.allowed)
    Random(seed).shuffle(options)
    return min(options,key=lambda b:book.support(p,b))


def updated(proposal,z):
    w=proposal["weight"]
    a=w*proposal["local_p"][z]
    b=(1-w)*proposal["global_p"][z]
    return a/(a+b)
