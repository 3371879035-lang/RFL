"""Freeze an evidence snapshot into a proposal; runs never get retrospective features."""
from dataclasses import dataclass

from rfl_calibration import distance, width
from rfl_sequences import Program


def sign(y, original):
    if original & ~y:
        return -1
    return int(y != original)


@dataclass(frozen=True)
class Trial:
    root: int
    early: tuple
    later: tuple | None
    anchor: int
    head: int
    joint: int


@dataclass(frozen=True)
class Contrast:
    root: int
    x: tuple
    effect: int


@dataclass(frozen=True)
class Read:
    roots: tuple
    head: float
    whole: float
    reach: float
    tail: float
    revised: float


def neighbors(rows, field, x, n, exclude=None):
    xs = [getattr(q,field) for q in rows]
    scale = width(xs) if xs else ()
    nearest = sorted((distance(getattr(r,field),x,scale), i, r) for i,r in enumerate(rows)
                     if r.root != exclude)[:n]
    return tuple((1/(1+d), q) for d,_,q in nearest)


def mean(rows, value):
    mass = sum(w for w,_ in rows)
    return sum(w*value(q) for w,q in rows)/mass if mass else 0.


@dataclass(frozen=True)
class Memory:
    trials: tuple[Trial, ...]
    later: tuple[Contrast, ...]
    revisions: tuple[tuple[int, int], ...]
    n: int

    @classmethod
    def from_trials(cls, trials, n):
        roots = {q.root for q in trials}
        assert len(roots) == len(trials)
        late = tuple(Contrast(q.root,q.later,sign(q.joint,q.head)) for q in trials if q.later is not None)
        revise = []
        for r in trials:
            other = neighbors(late,"x",r.later,n,r.root) if r.later is not None else ()
            test = r.joint if mean(other,lambda q:q.effect)>0 else r.head
            revise.append((r.root,sign(test,r.anchor)-sign(r.head,r.anchor)))
        return cls(tuple(trials),late,tuple(revise),n)

    def at_later(self, x):
        w = neighbors(self.later,"x",x,self.n)
        return mean(w,lambda q:q.effect), tuple(q.root for _,q in w)

    def at_head(self, x):
        w = neighbors(self.trials,"early",x,self.n)
        change = dict(self.revisions)
        reachable = tuple((v,q) for v,q in w if q.later is not None)
        start = mean(w,lambda q:sign(q.head,q.anchor))
        full = mean(w,lambda q:sign(q.joint,q.anchor))
        reach = mean(w,lambda q:q.later is not None)
        more = mean(reachable,lambda q:change[q.root])
        return Read(tuple(q.root for _,q in w),start,full,reach,more,start+reach*more)


MODES = ("context_single", "direct_end", "factorized")


@dataclass(frozen=True)
class Applicable(Program):
    mode: str
    memory: Memory
    generation: int

    def action(self,t,x,base,prefix):
        a = self.anchor.action(t,x,base)
        first = self.moves[0]
        if t==first.tick and a==first.before:
            p = self.memory.at_head(x)
            value = (p.head if self.mode=="context_single" else
                     p.whole if self.mode=="direct_end" else p.revised)
            return first.after if value>0 else a
        if self.mode!="context_single":
            last = self.moves[1]
            if t==last.tick and a==last.before and first.fired(self.anchor,prefix):
                v,_ = self.memory.at_later(x)
                return last.after if v>0 else a
        return a
