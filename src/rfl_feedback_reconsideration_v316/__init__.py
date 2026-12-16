"""Learn whether to act, stop considering the edit, or wait for a real new fact."""
from collections import Counter
from dataclasses import dataclass
from random import Random

import numpy as np

from rfl_fact_policy_choice_v312 import Fact,FrameDesign,observations,tables,predictive,choose
from rfl_revisable_policy_v313 import step_values
from rfl_whole_program_choice_v311 import Choice


KEEP,ACT,WAIT=0,1,2
METHODS=("forced","state","feedback")
STATE_DIM=11


def process(anchor,trace):
    t,a,b=anchor
    events=tuple(step_values(v) for v in trace[t:])
    return (len(events),a,b,sum(x[1] for x in events),sum(x[2] for x in events),
            int(any(x[3] for x in events)),int(any(x[4] for x in events)),*events[-1])


@dataclass(frozen=True)
class Case:
    root: int
    slot: int
    frame: tuple
    process: tuple
    results: tuple

    @property
    def key(self):
        return self.root,self.slot

    def possible(self):
        a,b,w=self.results
        return w is None and (a!=3 or b!=3) and bool(self.frame[8]&((3^a)|(3^b)))

    def view(self,mode):
        return (*self.frame,*self.process) if mode=="feedback" else self.frame


def fit(cases,mode,c):
    if not cases:
        return Choice(KEEP),dict(roots=0,records=0,complete=0,cv_base=0.,cv_chosen=0.)
    rows=tuple(Fact(q.root,q.view(mode),q.results) for q in cases)
    totals=Counter(q.root for q in rows)
    w=np.array([1/totals[q.root] for q in rows])
    design=FrameDesign(rows,3,c["folds"],c["sweeps"])
    obs,(n_full,_,_)=observations(rows,3,"all")
    y=obs.reshape(len(rows),-1)*w[:,None]
    v=y/np.maximum(1.,obs.sum(axis=(1,2)))[:,None]

    def suff(p,mask):
        return (design.regions[:,mask]@p[mask]).reshape((-1,2,2,24))

    scores=np.zeros(len(design.cuts)+1)
    for k in range(c["folds"]):
        test=design.fold==k
        if test.any():
            p=tables(suff(y,~test),c["sweeps"])
            scores+=(np.log(predictive(p))*suff(v,test)).sum(axis=(1,2,3))
    decision=choose(tables(suff(y,np.ones(len(rows),dtype=bool)),c["sweeps"]))
    default=int(decision[0,0])
    i=max((k for k in range(1,len(decision)) if decision[k,0]!=decision[k,1] and scores[k]>scores[0]),
          key=lambda k:(scores[k],-k),default=0)
    if i:
        axis,twice=design.cuts[i-1]
        q=Choice(default,axis,twice,int(decision[i,0]),int(decision[i,1]))
    else:
        q=Choice(default)
    return q,dict(roots=len(totals),records=len(rows),complete=n_full,
                  cv_base=float(scores[0]),cv_chosen=float(scores[i]))


def ask(cases,pool,c,seed):
    options=list(pool)
    if not options:
        return None
    a,_=fit(cases,"state",c)
    b,_=fit(cases,"feedback",c)
    paid=Counter(q.root for q in cases if q.results[2] is not None)
    Random(seed).shuffle(options)

    def votes(q):
        return a.read(q.frame),b.read(q.view("feedback"))

    def priority(q):
        u,v=votes(q)
        return u!=v,q.results[0]!=q.results[1],-paid[q.root]

    q=max(options,key=priority)
    return q,votes(q)
