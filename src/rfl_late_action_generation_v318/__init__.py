"""Generate a new late action from actually observed paired intervention responses."""
from collections import defaultdict
from dataclasses import dataclass
from math import log
from random import Random

from rfl_recurrence import subset_value
from rfl_unoffered_actions_v314 import ACTIONS,Book,Position,Pair,response,category,coverage,updated


@dataclass(frozen=True)
class Effect:
    root: int
    frame: tuple
    action: int
    before: int
    after: int


class Reader:
    def __init__(self,rows,n):
        self.rows=tuple(rows)
        self.n=n
        self.by_key=defaultdict(list)
        for r in self.rows:
            self.by_key[r.frame[9],r.frame[10],r.action].append(r)
        self.scale={k:tuple(max(1,max(v)-min(v)) for v in zip(*(r.frame for r in rs)))
                    for k,rs in self.by_key.items()}
        self.cache={}

    def value(self,frame,b):
        k=frame[9],frame[10],b
        key=frame,b
        if key not in self.cache:
            source=self.by_key.get(k,())
            s=self.scale.get(k,())
            ds=sorted((sum(abs(y-x)/q for x,y,q in zip(frame,r.frame,s,strict=True)),i,r)
                      for i,r in enumerate(source))
            seen=set()
            wt=1.
            val=0.
            for d,_,r in ds:
                if r.root in seen:
                    continue
                w=1/(1+d)
                val+=w*subset_value(r.before,r.after)
                wt+=w
                seen.add(r.root)
                if len(seen)==self.n:
                    break
            self.cache[key]=val/wt
        return self.cache[key]

    def choose(self,frame):
        a,old=frame[9:11]
        v,b=max((self.value(frame,b),b) for b in ACTIONS if b!=a)
        if v>0:
            # Symmetric factual effects need not gratuitously discard the existing proposal.
            return old if self.value(frame,old)==v else b
        return None


def focus(pos,k):
    # Compress the 36 actually observed response categories to the question's goal relevance.
    live=pos.x[8]
    old=pos.observed[2]&live
    after=(k%4)&live
    if after&~old:
        return 0
    if old&~after:
        return 1
    if pos.missing&1 and (k//4)//3==2:
        return 2
    return 3


def reduce(p,pos):
    q=[0.]*4
    for k,v in enumerate(p):
        q[focus(pos,k)]+=v
    return q


def hypothesis(book,pos,trust,c,seed):
    w=c["switch_prior"]+(1-2*c["switch_prior"])*trust
    order=list(pos.allowed)
    Random(seed).shuffle(order)

    def predict(b):
        p,q=book.forecasts(pos,b,c["neighbors"],c["forecast_noise"])
        g,h=reduce(p,pos),reduce(q,pos)
        m=[(1-w)*a+w*b for a,b in zip(g,h,strict=True)]
        i=sum(((1-w)*a*log(a/z) if a else 0.)+(w*b*log(b/z) if b else 0.)
              for a,b,z in zip(g,h,m,strict=True) if z)
        return dict(action=b,weight=w,global_p=p,local_p=q,info=i,
                    val=m[1]+m[2]-m[0],support=book.support(pos,b))
    return max(map(predict,order),key=lambda x:(round(x["val"],12),round(x["info"],12),-x["support"]))
