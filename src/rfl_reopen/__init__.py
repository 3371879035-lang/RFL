"""Reopen a hypothesis by practicing another action on the real reached suffix."""
from dataclasses import dataclass
from random import Random

from rfl_applicability import neighbors, sign
from rfl_sequences import Program, beats


def remaining(visible, head, old):
    return visible & ~(head | old)


@dataclass(frozen=True)
class Probe:
    case: int
    where: tuple
    asking: tuple
    goal: int
    action: int
    anchor: int
    head: int
    old: int
    tried: int

    @property
    def supports(self):
        return bool(self.tried & self.goal) and beats(self.tried,(self.anchor,self.head,self.old))

    @property
    def root(self):
        return self.case


def context(x,g):
    return (*x,int(bool(g&1)),int(bool(g&2)))


def choose(x, g, actions, notes, mode, key, n):
    """Consult earlier paid outcomes; equal practice has the same unconditioned draw."""
    reading = {}
    for a in actions:
        rows = [q for q in notes if q.action==a]
        pieces = neighbors(rows,"asking",context(x,g),n)
        success = sum(w for w,r in pieces if r.supports)
        failure = sum(w for w,r in pieces if not r.supports)
        def draw(p,q):
            return Random(key*251+7937*a).betavariate(1+p,1+q)
        reading[a] = dict(success=success,failure=failure,roots=tuple(r.root for _,r in pieces),
                          informed=draw(success,failure),unconditioned=draw(0,0))
    uniform = max(actions,key=lambda a:reading[a]["unconditioned"])
    selected = uniform if mode=="open_uniform" else max(actions,key=lambda a:reading[a]["informed"])
    return selected, uniform, reading


def softened(pairs, effect):
    return sum(w*effect(q) for w,q in pairs)/(1+sum(w for w,_ in pairs))


@dataclass(frozen=True)
class Flexible(Program):
    known: object
    notes: tuple[Probe, ...]

    def read(self,x):
        n = self.known.memory.n
        w = neighbors(self.known.memory.later,"x",x,n)
        old = softened(w,lambda q:q.effect)
        possible = sorted({r.action for r in self.notes if r.supports})
        scores = {}
        for a in possible:
            w = neighbors([q for q in self.notes if q.action==a],"where",x,n)
            scores[a] = softened(w,lambda q:sign(q.tried,q.head))
        return old,scores

    def action(self,t,x,base,prefix):
        original = self.known.action(t,x,base,prefix)
        front,tail = self.moves
        if (t!=tail.tick or self.anchor.action(t,x,base)!=tail.before
                or not front.fired(self.anchor,prefix)):
            return original
        old,scores = self.read(x)
        if scores:
            a = max(scores,key=scores.__getitem__)
            if scores[a]>max(old,0.):
                return a
        return original
