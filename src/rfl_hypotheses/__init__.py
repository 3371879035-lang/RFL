"""Data-derived, prospectively tested applicability hypotheses for real interventions."""
from collections import defaultdict
from dataclasses import dataclass, field
from math import log, sqrt

from rfl_decisions import Edit, Policy, estimate
from rfl_practice import Boundary, evidence, histogram, mass, relation

GAIN, HARM, SAME, TRADE = range(4)
EFFECT = (1,-1,0,-1)


def category(old,new):
    return {1:GAIN,-1:HARM,0:SAME,2:TRADE}[relation(old,new)]


def anchor(row):
    return row.visit.t,row.visit.action,row.other


def mark(row):
    return category(row.ordinary,row.alternative)


def distribution(rows):
    return histogram((mark(r) for r in rows),4)


@dataclass(frozen=True)
class Hypothesis:
    gate: Boundary
    born: tuple[int,...]
    flat: tuple
    split: tuple

    def predict(self,x):
        s = self.gate.branch(x)
        return s,self.flat,self.split[s]


def induce(rows):
    """Nominate (not approve) a boundary from one real, fixed contrast."""
    all_counts = distribution(rows)
    if not all_counts[GAIN] or not all_counts[HARM]+all_counts[TRADE]:
        return None
    top, chosen = None,None
    axes = [sorted(set(v)) for v in zip(*(f.visit.x for f in rows))]
    for j,values in enumerate(axes):
        for a,b in zip(values,values[1:]):
            boundary = Boundary(j,a+b)
            groups = [[f for f in rows if boundary.branch(f.visit.x)==i] for i in (0,1)]
            counts = tuple(distribution(g) for g in groups)
            margins = [n[GAIN]-n[HARM]-n[TRADE] for n in counts]
            if margins[0]*margins[1]>=0:
                continue
            merit = sum(map(evidence,counts))
            if top is None or merit>top[0]:
                top,chosen = (merit,counts),boundary
    if chosen is None:
        return None
    return Hypothesis(chosen,tuple(f.case for f in rows),mass(all_counts),tuple(map(mass,top[1])))


@dataclass(frozen=True)
class Prediction:
    version: int
    side: int
    flat: tuple
    split: tuple


@dataclass
class Trial:
    idea: Hypothesis
    answers: list[tuple[int,int,int,float]] = field(default_factory=list)

    @property
    def log_support(self):
        return sum(r[-1] for r in self.answers)

    @property
    def counts(self):
        return tuple(sum(r[1]==j for r in self.answers) for j in (0,1))

    @property
    def state(self):
        if not all(self.counts):
            return "pending"
        return "supported" if self.log_support>0 else "rejected"


class Notebook:
    """One physically used incumbent at a time. No trajectory from another policy is evidence."""
    def __init__(self):
        self.facts = defaultdict(list)
        self.theories = defaultdict(list)

    def prepare(self,k):
        versions = self.theories[k]
        if not versions or (versions[-1].state=="rejected" and
                len(versions[-1].idea.born)<len(self.facts[k])):
            idea = induce(self.facts[k])
            if idea:
                versions.append(Trial(idea))
                return len(versions)-1,idea
        return None

    def view(self,k):
        versions = self.theories.get(k,())
        if versions and versions[-1].state!="rejected":
            return versions[-1]
        return None

    def predict(self,k,x):
        recent = self.view(k)
        if recent:
            n = len(self.theories[k])-1
            side,p,q = recent.idea.predict(x)
            return Prediction(n,side,p,q)
        return None

    def admit(self,row,prediction=None):
        k = anchor(row)
        self.facts[k].append(row)
        if prediction is None:
            return None
        tr = self.theories[k][prediction.version]
        side,p,q = tr.idea.predict(row.visit.x)
        assert (side,p,q)==(prediction.side,prediction.flat,prediction.split)
        c = mark(row)
        d = log(q[c]/p[c])
        tr.answers.append((row.case,side,c,d))
        return d

    def novelty_rank(self,k,observed=None):
        rows = self.facts.get(k,())
        known = [f for f in rows if f.ordinary==observed] if observed is not None else ()
        mean,info = estimate(known or rows)
        return (max(0.,mean)+info)/sqrt(1+len(rows))

    def preferred_cells(self):
        """Revisit real directional evidence; even an adverse result can start a question."""
        grades = {}
        for k, rows in self.facts.items():
            if not rows:
                continue
            counts = distribution(rows)
            success, harm = counts[GAIN], counts[HARM]+counts[TRADE]
            claim = self.view(k)
            grade = (bool(claim), bool(success and harm), bool(success), bool(harm), -len(rows))
            grades[k] = grade
        if not grades:
            return ()
        best = max(grades.values())
        return tuple(k for k in sorted(grades) if grades[k]==best)


def divergence(p,q):
    return .5*sum(a*log(2*a/(a+b))+b*log(2*b/(a+b)) for a,b in zip(p,q))


def select(book,k,visible,count,directed,rng):
    """Visible tuples are true reached (root, public decision); no outcomes are passed."""
    left = list(visible)
    chosen = []
    if not directed:
        return rng.sample(left,min(count,len(left)))
    claim = book.view(k)
    if claim is not None:
        sides = list(claim.counts)
        while left and len(chosen)<count:
            def criterion(r):
                side,flat,split = claim.idea.predict(r[1].x)
                return (-sides[side],divergence(flat,split))
            best = max(map(criterion,left))
            picked = rng.choice([r for r in left if criterion(r)==best])
            sides[claim.idea.gate.branch(picked[1].x)] += 1
            chosen.append(picked)
            left.remove(picked)
        return chosen

    seen = [f.visit.x for f in book.facts.get(k,())]
    all_x = seen+[v.x for _,v in visible]
    width = [max(z)-min(z) or 1 for z in zip(*all_x)]
    while left and len(chosen)<count:
        def distance(r):
            if not seen:
                return 0
            return min(sum(abs(a-b)/w for a,b,w in zip(r[1].x,y,width)) for y in seen)
        best = max(map(distance,left))
        picked = rng.choice([r for r in left if distance(r)==best])
        chosen.append(picked)
        left.remove(picked)
        seen.append(picked[1].x)
    return chosen


@dataclass(frozen=True)
class Draft:
    current: Policy
    full: Policy
    ungated: Policy | None
    cell: tuple[int,int,int] | None
    theory: int | None
    sides: tuple[int,...]


def merit(rows):
    labels = [mark(f) for f in rows]
    return sum(EFFECT[z] for z in labels)/(len(labels)+2)


def draft(book,current,seen_cells):
    candidates = []
    for k in sorted(seen_cells):
        t,a,b = k
        rows = book.facts[k]
        tr = book.view(k)
        if tr is not None and tr.state=="supported":
            gate = tr.idea.gate
            scores = [merit([f for f in rows if gate.branch(f.visit.x)==j]) for j in (0,1)]
            live = tuple(j for j,z in enumerate(scores) if z>0)
            if len(live)==1:
                edit = Edit(t,a,b,gate,live[0],scores[live[0]])
                flat = Edit(t,a,b,None,0,edit.merit)
                full = Policy((*current.layers,(edit,)))
                plain = Policy((*current.layers,(flat,)))
                ob = Draft(current,full,plain,k,len(book.theories[k])-1,live)
                candidates.append(((1,tr.log_support,edit.merit),ob))
                continue
        s = merit(rows)
        if s>0:
            full = Policy((*current.layers,(Edit(t,a,b,None,0,s),)))
            candidates.append(((0,s,len(rows)),Draft(current,full,None,k,None,())))
    return max(candidates,key=lambda x:x[0])[1] if candidates else Draft(current,current,None,None,None,())
