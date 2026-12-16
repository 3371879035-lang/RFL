"""Separately remember source effects and effects on the actual receiving program."""
from dataclasses import dataclass

from rfl_applicability import sign
from rfl_calibration import distance, width
from rfl_sequences import Program


@dataclass(frozen=True,order=True)
class EditKey:
    t: int
    was: int
    try_: int


@dataclass(frozen=True)
class Context:
    key: EditKey
    x: tuple
    lineage: tuple


@dataclass(frozen=True)
class Fact:
    root: int
    context: Context
    nominal: int
    actual: int
    valid_source: bool

    @property
    def state(self):
        return sign(self.actual,self.nominal)


def past(actor,prefix):
    return tuple(int(m.fired(actor.anchor,prefix)) for m in actor.moves)


@dataclass(frozen=True)
class Belief:
    mass: tuple
    from_roots: tuple
    to_roots: tuple

    @property
    def size(self):
        return sum(self.mass)

    @property
    def mean(self):
        return (self.mass[2]-self.mass[0])/self.size

    @property
    def information(self):
        net=self.mass[2]-self.mass[0]
        value=sum(w/self.size*max(0.,(net+q)/(self.size+1)) for q,w in zip((-1,0,1),self.mass))
        return max(0.,value-max(0.,self.mean))


@dataclass(frozen=True)
class Scope:
    origin: tuple[Fact,...]
    destination: tuple[Fact,...]
    n: int

    def keys(self):
        return {r.context.key for r in self.origin if r.valid_source}|{
                r.context.key for r in self.destination if r.state>0}

    def consult(self,context):
        k=context.key
        o=[q for q in self.origin if q.context.key==k]
        new=[q for q in self.destination if q.context.key==k]
        scale=width([q.context.x for q in (*o,*new)]+[context.x])

        def pick(rows):
            ranking=sorted((distance(context.x,r.context.x,scale)
                            +sum(a!=b for a,b in zip(context.lineage,r.context.lineage)),i,r)
                           for i,r in enumerate(rows))
            return [(1/(1+d),r) for d,_,r in ranking[:self.n]]
        a,b=pick(o),pick(new)
        w0=max(1.,sum(v for v,_ in a))
        mass=[1/3]*3
        for w,r in a:
            mass[1+r.state]+=w/w0
        for w,r in b:
            mass[1+r.state]+=w
        return Belief(tuple(mass),tuple(r.root for _,r in a),tuple(r.root for _,r in b))


@dataclass(frozen=True)
class OneTest(Program):
    backbone: object
    key: EditKey

    def action(self,t,x,base,prefix):
        a=self.backbone.action(t,x,base,prefix)
        return self.key.try_ if (t,a)==(self.key.t,self.key.was) else a


@dataclass(frozen=True)
class Scoped(Program):
    backbone: object
    notes: Scope

    def choice(self,t,x,was,prefix):
        candidates=sorted(k for k in self.notes.keys() if k.t==t and k.was==was)
        if candidates:
            lineage=past(self.backbone,prefix)
            m,k=max((self.notes.consult(Context(k,x,lineage)).mean,k) for k in candidates)
            return k.try_ if m>0 else was
        return was

    def action(self,t,x,base,prefix):
        base_action=self.backbone.action(t,x,base,prefix)
        a=self.choice(t,x,base_action,prefix)
        if a!=base_action and not any(
                s.at.action!=self.backbone.action(s.at.t,s.at.x,s.at.base,prefix[:i])
                for i,s in enumerate(prefix)):
            return a
        return base_action
