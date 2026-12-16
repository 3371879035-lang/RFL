"""Learn applicability of real substitutions under a named continuation program."""
from collections import defaultdict
from dataclasses import dataclass

from rfl_calibration import distance,width
from rfl_recurrence import subset_value


@dataclass(frozen=True)
class Contrast:
    root: int
    goal: int
    proposal: int
    tried: int
    view: tuple
    reference: int
    outcome: int

    @property
    def effect(self):
        return subset_value(self.reference,self.outcome)


class Credit:
    def __init__(self,observations,n):
        self.rows=tuple(observations)
        self.n=n
        self.scale=width([r.view for r in self.rows])
        self.cells=defaultdict(list)
        episodes=defaultdict(dict)
        self.cache={}
        for r in self.rows:
            self.cells[r.proposal,r.goal,r.tried].append(r)
            episodes[r.root][r.tried]=r
        checks=[]
        for root,group in episodes.items():
            q=next(iter(group.values()))
            guesses=self.options(q.view,q.proposal,q.goal,root)
            checks.append((group,tuple(q for q in guesses if q[0] in group)))
        radii=sorted({x[2] for _,guesses in checks for x in guesses})
        self.radius=-1.
        self.validated_effect=0
        self.validated_changes=0
        for radius in radii:
            effect,changes=0,0
            for group,guesses in checks:
                proposed=self.choose(guesses,radius)
                if proposed is not None:
                    effect+=group[proposed[0]].effect
                    changes+=1
            if effect>self.validated_effect:
                self.radius=radius
                self.validated_effect=effect
                self.validated_changes=changes

    def evidence(self,view,proposal,goal,a,exclude=None):
        key=(view,proposal,goal,a,exclude)
        if key not in self.cache:
            rows=self.cells.get((proposal,goal,a),())
            ordered=sorted((distance(view,r.view,self.scale)/len(view),i,r)
                           for i,r in enumerate(rows) if r.root!=exclude)
            used=set()
            masses=[]
            for d,_,r in ordered:
                if r.root in used:
                    continue
                used.add(r.root)
                masses.append((d,r.root,r.effect))
                if len(masses)==self.n:
                    break
            n=sum(1/(1+d) for d,_,_ in masses)
            y=sum(v/(1+d) for d,_,v in masses)
            self.cache[key]=(a,y/(1+n),masses[0][0],
                             tuple(r for _,r,_ in masses)) if masses else None
        return self.cache[key]

    def options(self,view,proposal,goal,exclude=None):
        return tuple(e for a in range(4) if a!=proposal
                     if (e:=self.evidence(view,proposal,goal,a,exclude)) is not None)

    @staticmethod
    def choose(guesses,radius):
        return max((q for q in guesses if q[1]>0. and q[2]<=radius),
                   key=lambda q:(q[1],-q[2],-q[0]),default=None)

    def read(self,view,proposal,goal):
        return self.choose(self.options(view,proposal,goal),self.radius)

    def describe(self):
        return dict(radius=self.radius,rows=len(self.rows),
                    held_root_effect=self.validated_effect,held_root_changes=self.validated_changes)


def view(e):
    return (*e["state"],*e["response"],e["prior"])
