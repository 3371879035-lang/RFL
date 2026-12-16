"""Two evidence channels from the same prospective physical feedback."""
from dataclasses import dataclass, field
from math import log,sqrt

from rfl_hypotheses import (Notebook, Hypothesis, SAME, mark, anchor, induce,
                            select, divergence)


def factors(p):
    """Probability of an actual endpoint difference; distribution if it occurs."""
    e=1-p[SAME]
    return e,tuple(q/e for i,q in enumerate(p) if i!=SAME)


def split_log(flat,conditioned,actual):
    joint=log(conditioned[actual]/flat[actual])
    if actual==SAME:
        return joint,joint,0.
    e0,e1=1-flat[SAME],1-conditioned[SAME]
    return joint,log(e1/e0),log((conditioned[actual]/e1)/(flat[actual]/e0))


@dataclass(frozen=True)
class Answer:
    case: int
    side: int
    result: int
    joint: float
    occurrence: float
    direction: float


@dataclass
class Trial:
    idea: Hypothesis
    direction_only: bool
    answers: list[Answer]=field(default_factory=list)

    @property
    def counts(self):
        return tuple(sum(r.side==j for r in self.answers) for j in (0,1))

    @property
    def informative(self):
        return tuple(sum(r.side==j and r.result!=SAME for r in self.answers) for j in (0,1))

    @property
    def joint(self):
        return sum(r.joint for r in self.answers)

    @property
    def occurrence(self):
        return sum(r.occurrence for r in self.answers)

    @property
    def direction(self):
        return sum(r.direction for r in self.answers)

    @property
    def log_support(self):
        return self.direction if self.direction_only else self.joint

    @property
    def state(self):
        if not all(self.counts) or (self.direction_only and not any(self.informative)):
            return "pending"
        return "supported" if self.log_support>0 else "rejected"


class Ledger(Notebook):
    def __init__(self,direction_only):
        super().__init__()
        self.direction_only=direction_only

    def prepare(self,k):
        seq=self.theories[k]
        if not seq or (seq[-1].state=="rejected" and len(seq[-1].idea.born)<len(self.facts[k])):
            h=induce(self.facts[k])
            if h is not None:
                seq.append(Trial(h,self.direction_only))
                return len(seq)-1,h
        return None

    def admit(self,row,prediction=None):
        k=anchor(row)
        self.facts[k].append(row)
        if prediction is None:
            return None
        tr=self.theories[k][prediction.version]
        s,p0,p1=tr.idea.predict(row.visit.x)
        assert (s,p0,p1)==(prediction.side,prediction.flat,prediction.split)
        c=mark(row)
        a=Answer(row.case,s,c,*split_log(p0,p1,c))
        tr.answers.append(a)
        return a


def budget_value(p,q):
    e0,g0=factors(p)
    e1,g1=factors(q)
    chance=(e0+e1)/2
    return chance*divergence(g0,g1),chance


def choose(ledger,k,visible,slots,method,rng):
    h=ledger.view(k)
    if method!="weighted" or h is None:
        return select(ledger,k,visible,slots,method!="random",rng)
    m=list(h.informative)
    left=[]
    for r,at in visible:
        side,p,q=h.idea.predict(at.x)
        valt,exposure=budget_value(p,q)
        left.append(((r,at),side,valt,exposure))
    chosen=[]
    while left and len(chosen)<slots:
        def rank(row):
            return row[2]/sqrt(1+m[row[1]])
        top=max(map(rank,left))
        take=rng.choice([v for v in left if rank(v)==top])
        left.remove(take)
        chosen.append(take[0])
        m[take[1]]+=take[3]  # temporary expected allocation only; no learning
    return chosen
