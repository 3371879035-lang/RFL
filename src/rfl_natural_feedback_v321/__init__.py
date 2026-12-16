"""Use actual task feedback to choose whether to act now, observe ordinary work, or probe."""
from dataclasses import asdict,dataclass,replace

from rfl_live_probe_v320 import ACTIONS,Memory as Paid,Offer,Probe,choose,weight
from rfl_recurrence import subset_value

DRAFTS=("direct","natural","paid")
MODES=("measured","projected","matched","without_natural","natural_only")
KEEP=Offer()


class Experience:
    def __init__(self):
        self.paid=Paid()
        self.natural={}

    def hear(self,r):
        if r.probe==r.frame[-2]:
            self.natural[r.root]=r
        else:
            self.paid.hear(r)

    def freeze(self):
        return Candidates(self.paid.view,tuple(self.natural.values()))


class Candidates:
    def __init__(self,paid,normal):
        self.paid=paid
        self.normal=normal
        self.scale=paid.scale or tuple(max(1,max(v)-min(v)) for v in zip(*(r.frame for r in normal)))
        self.natural=tuple(Probe(q,tuple(r for r in normal if r.probe==q),self.scale) for q in ACTIONS)
        self.cache={}

    def offers(self,x):
        if x not in self.cache:
            D=self.paid.decide(x,"direct")
            N=self.natural[x[-2]].offer(x,0.)
            P=max(self.paid.forecast(x),key=lambda v:(v.informed if v.info>1e-12 else -2.,v.info,-v.action))
            self.cache[x]=(D,replace(N,mode="watch") if N.informed>0 else KEEP,
                           P if P.info>1e-12 and P.informed>0 else KEEP)
        return self.cache[x]

    def read(self,x,q,reply):
        if q.mode=="watch":
            p=self.natural[q.action]
            v=p.tail(reply,p.weights(x))
            return choose(v)[1],v
        return self.paid.read(x,q,reply)


@dataclass(frozen=True)
class Practice:
    root: int
    frame: tuple
    choices: tuple
    results: tuple
    cost: tuple

    def effect(self,i):
        return subset_value(self.results[0],self.results[i+1])


class Route:
    """Compare the exact programs just practised, not their component projections."""
    def __init__(self,candidates,rows=()):
        self.candidates=candidates
        self.rows=tuple(rows)
        self.samples={}
        for i,k in enumerate(DRAFTS):
            for r in self.rows:
                a=r.choices[i]
                if a.mode!="keep":
                    self.samples.setdefault((k,a.action),[]).append(r)
        self.scale=candidates.scale or (1,)*len(self.rows[0].frame) if self.rows else candidates.scale
        self.cache={}

    def forecasts(self,x,offers):
        if x not in self.cache:
            tested=[]
            for i,(k,o) in enumerate(zip(DRAFTS,offers,strict=True)):
                rs=self.samples.get((k,o.action),()) if o.mode!="keep" else ()
                w=[weight(x,r.frame,self.scale) for r in rs]
                z=2+sum(w)
                tested.append((sum(v*r.effect(i) for v,r in zip(w,rs,strict=True))/z,
                               sum(v*(r.cost[i+1]-r.cost[0]) for v,r in zip(w,rs,strict=True))/z,len(rs)))
            self.cache[x]=tuple(tested)
        return self.cache[x]

    def pick(self,x,mode):
        opts=self.candidates.offers(x)
        if mode in DRAFTS:
            return opts[DRAFTS.index(mode)],None
        measured=self.forecasts(x,opts)
        projected=tuple(q.informed for q in opts)
        rank=(projected if mode=="projected" else tuple(v for v,_,_ in measured))
        allowed=(1,) if mode=="natural_only" else (0,2) if mode=="without_natural" else (0,1,2)
        j=max(allowed,key=lambda i:(rank[i],0 if mode=="projected" else -measured[i][1],-i))
        actual=DRAFTS[j] if rank[j]>1e-12 else "keep"
        return (opts[j] if actual!="keep" else KEEP),dict(
            chosen=actual,projected=projected,measured=measured,offers=tuple(map(asdict,opts))
        )

    def read(self,x,q,reply):
        return self.candidates.read(x,q,reply)

    def spec(self):
        return dict(direct=len(self.candidates.paid.direct),natural=len(self.candidates.normal),
                    paid=len(self.candidates.paid.replies),practice=len(self.rows))

