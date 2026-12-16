
"""Learn transferable action-at-time hypotheses after actual single-axis counterevidence."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from rfl_own_choice_feedback_v328 import ACTIONS, Book as CommonBook, Fact, Neighborhood, Question
from rfl_own_choice_feedback_v328 import alternatives


def repairs(trial, failed):
    return (not trial.native & ~trial.changed and trial.changed!=failed.changed
            and not failed.changed & ~trial.changed)


@dataclass(frozen=True)
class Family:
    taken: Fact
    action: Fact
    time: Fact
    joined: Fact

    @property
    def interaction(self):
        return self.joined.direction-self.action.direction-self.time.direction+self.taken.direction


def propose(taken,action,time,frames,done,common,order):
    """Do not use answers to either of the two new questions."""
    if repairs(action,taken) or repairs(time,taken):
        return None
    assert taken.q.frame==action.q.frame and taken.q.key==time.q.key
    assert taken.q.frame.now.tick!=time.q.frame.now.tick
    here=Question(time.q.frame,action.q.action)
    assert here not in done
    menu=alternatives(taken.q,frames,order)
    options=[q for v in menu.values() for q in v if q not in done]
    if not options:
        return None
    other=max(options,key=lambda q:(round(common.read(q).revised,12),*common.coverage(q)))
    return here,other


class Bank:
    def __init__(self,rows,families=()):
        self.single=Neighborhood(rows)
        self.refs=tuple(families)
        self.anchor=np.array([r.taken.q.frame.event() for r in families],dtype=float) if families else None
        if self.anchor is not None:
            self.width=np.maximum(np.ptp(self.anchor,axis=0),1.)
            self.span=np.array([r.joined.q.frame.now.tick-r.taken.q.frame.now.tick for r in families])

    def weights(self,q,history,linked):
        w=self.single.weights(q)
        if not linked or self.anchor is None or not history:
            return w,0.
        a,_,mask=q.key
        now=q.frame.now.tick
        past=[x for x in history if x.now.action==a and x.now.current[-1]==mask and x.now.tick<now]
        if not past:
            return w,0.
        u=np.array([p.event() for p in past],dtype=float)
        time=np.array([now-p.now.tick for p in past])
        d=(np.abs(self.anchor[:,None,:]-u[None,:,:])/self.width).mean(axis=2)
        lag=np.abs(self.span[:,None]-time[None,:])/14.
        match=(1.+(d+lag).min(axis=1))**-2
        available=self.span>0
        if not available.any():
            return w,0.
        v=w.copy()
        y=w[available]*match[available]
        v[available]=y*(w[available].sum()/y.sum())
        return v,float(np.abs(w-v).sum())

    def value(self,q,history,base,ref,linked):
        w,shift=self.weights(q,history,linked)
        n=np.bincount(self.single.native,weights=w,minlength=4)
        d=np.bincount(self.single.native,weights=w*self.single.direction,minlength=4)
        return float(ref@((2.*base+d)/(2.+n))),shift


class Book:
    def __init__(self,nominal,ordinary,own,joined=(),single=()):
        self.common=CommonBook(nominal,ordinary,own)
        self.joined=tuple(joined)
        self.single=tuple(single)
        groups=defaultdict(list)
        more=defaultdict(list)
        for f in self.joined:
            groups[f.joined.q.key].append(f)
        for r in self.single:
            more[r.q.key].append(r)
        self.j={k:Bank([r.joined for r in f],f) for k,f in groups.items()}
        self.s={k:Bank(rs) for k,rs in more.items()}
        self.cache={}

    def value(self,q,history,mode):
        m=self.common.read(q)
        bank=(self.s if mode=="single" else self.j).get(q.key) if mode!="base" else None
        if bank is None:
            return m.revised,m.base,0,0.
        v,d=bank.value(q,history,m.revised,self.common.reference(q.frame),mode=="linked")
        return v,m.base,bank.single.roots,d

    def decide(self,frame,history,mode):
        key=frame,tuple(history),mode
        if key not in self.cache:
            read={b:self.value(Question(frame,b),history,mode) for b in ACTIONS if b!=frame.now.action}
            b=max(read,key=lambda b:(round(read[b][0],12),-b))
            score,raw,n,shift=read[b]
            self.cache[key]=(b if score>1e-12 else None,
                             dict(proposal=b,value=score,raw=raw,extra_roots=n,weight_shift=shift))
        return self.cache[key]
