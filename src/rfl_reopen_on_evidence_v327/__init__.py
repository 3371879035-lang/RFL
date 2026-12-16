
"""Competing explanations of when to revise, checked by real matched trials."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import exp, log

import numpy as np

from rfl_prospective_unknown_v323 import ACTIONS, Site

SAME, GAIN, LOSS, TRADE = range(4)
PRIOR = np.array([2., .05, .025, .025])
DIRECTION = np.array([0., 1., -1., -1.])


def label(new, old):
    return (TRADE if new & ~old else LOSS) if old & ~new else (GAIN if new != old else SAME)


@dataclass(frozen=True)
class Frame:
    origin: Site
    now: Site

    def clock(self):
        z = self.origin
        return (*z.past, *z.current, z.action, self.now.tick-z.tick)

    def event(self):
        s = self.now
        return (*s.past, *s.current)

    @property
    def nominal(self):
        t = self.now
        return t.tick, t.action, t.current[-1]


@dataclass(frozen=True)
class Question:
    frame: Frame
    action: int

    @property
    def key(self):
        s = self.frame.now
        return s.action, self.action, s.current[-1]


@dataclass(frozen=True)
class Trial:
    question: Question
    native: int
    alternative: int
    steps: tuple
    forecast: tuple  # Q_clock, Q_live, both bound before seeing either answer


@dataclass(frozen=True)
class Estimate:
    # Four rows for all possible factual original results, not known at choice.
    clock: tuple
    live: tuple
    clock_value: float
    live_value: float
    trust: float
    count: int
    at_tick: int

    def value(self, mode):
        if mode == "clock":
            return self.clock_value
        if mode == "live":
            return self.live_value
        w = .5 if mode == "even" else self.trust
        return (1-w)*self.clock_value + w*self.live_value


def log_evidence(trial):
    y = label(trial.alternative, trial.native)
    c, f = trial.forecast
    return log(f[trial.native][y])-log(c[trial.native][y])


class Examples:
    def __init__(self, trials):
        frames=[r.question.frame for r in trials]
        self.clock=np.array([f.clock() for f in frames],dtype=float)
        self.event=np.array([f.event() for f in frames],dtype=float)
        self.clock_range=np.maximum(np.ptp(self.clock,axis=0), 1.)
        self.event_range=np.maximum(np.ptp(self.event,axis=0), 1.)
        roots=Counter(f.now.root for f in frames)
        self.unique=len(roots)
        self.per_root=np.array([1./roots[f.now.root] for f in frames])
        self.by_tick=Counter(f.now.tick for f in frames)
        self.labels=np.array([4*r.native+label(r.alternative,r.native) for r in trials])
        self.evidence=np.array([log_evidence(r) for r in trials])

    def measure(self, f):
        u=np.abs(self.clock-f.clock())/self.clock_range
        v=np.abs(self.event-f.event())/self.event_range
        wc=self.per_root/(1.+u.mean(axis=1))**2
        wf=self.per_root/(1.+(u.mean(axis=1)+v.mean(axis=1))/2.)**2
        c,e=(np.bincount(self.labels,weights=w,minlength=16).reshape(4,4)+PRIOR
             for w in (wc,wf))
        odds=float(np.dot(wf,self.evidence))
        if odds>=0:
            trust=1./(1.+exp(-odds))
        else:
            odds=exp(odds)
            trust=odds/(1.+odds)
        return c/c.sum(axis=1,keepdims=True), e/e.sum(axis=1,keepdims=True), trust


class Book:
    def __init__(self, nominals, trials=()):
        self.nominals={k:tuple(a) for k,a in nominals.items()}
        self.trials=tuple(trials)
        grouped=defaultdict(list)
        for trial in self.trials:
            grouped[trial.question.key].append(trial)
        self.examples={k:Examples(t) for k,t in grouped.items()}
        self.memo={}
        self.prior=np.tile(PRIOR/PRIOR.sum(),(4,1))

    def forecast(self,q):
        if q not in self.memo:
            f=q.frame
            z=np.array(self.nominals.get(f.nominal,(0,0,0,0)),dtype=float)
            mask=f.now.current[-1]
            z+=.5*np.array([not (j&~mask) for j in ACTIONS])
            z/=z.sum()
            rows=self.examples.get(q.key)
            c,v,w=rows.measure(f) if rows else (self.prior,self.prior,.5)
            self.memo[q]=Estimate(tuple(map(tuple,c.tolist())),tuple(map(tuple,v.tolist())),
                                  float(z@c@DIRECTION),float(z@v@DIRECTION),w,
                                  rows.unique if rows else 0,rows.by_tick[f.now.tick] if rows else 0)
        return self.memo[q]

    def propose(self,f,mode):
        moves=[(b,self.forecast(Question(f,b))) for b in ACTIONS if b!=f.now.action]
        b,m=max(moves,key=lambda z:(round(z[1].value(mode),12),-z[0]))
        return (b if m.value(mode)>1e-12 else None),b,m

    def ask(self,frames,mode,order):
        """Two REAL sites with same incumbent, replacement and feasible goals.

        No result, hidden world or simulated answer enters this rank.
        """
        grouped=defaultdict(list)
        for f in frames:
            for b in order:
                if b!=f.now.action:
                    q=Question(f,b)
                    grouped[q.key].append(q)
        best=None
        for group in grouped.values():
            for a,b in combinations(group,2):
                p,q=self.forecast(a),self.forecast(b)
                dc=q.clock_value-p.clock_value
                df=q.live_value-p.live_value
                reverses=dc*df<0
                count=p.count  # both moments have the same scope
                local=p.at_tick+q.at_tick
                evidence=(reverses,round(abs(df-dc),12)) if mode=="active" else ()
                rank=(*evidence,-count,-local)
                if best is None or rank>best[0]:
                    best=rank,(a,b),dict(clock_delta=dc,live_delta=df,reverses=reverses,
                                         known=count,at_ticks=local)
        return None if best is None else best[1:]
