"""Reopen a physically retained edit without treating a normal failure as blame."""
from dataclasses import dataclass

from rfl_decisions import Contrast, Policy, estimate
from rfl_hypotheses import induce,merit
from rfl_practice import Boundary
from rfl_whole_choice import dominates


@dataclass(frozen=True)
class Link:
    parent: Policy
    sibling: Policy | None
    tick: int
    origin: tuple[int,str]
    seen: tuple


@dataclass(frozen=True)
class Pair:
    case: int
    live: object
    parent: object
    live_result: int
    parent_result: int

    def possible_recovery(self):
        return Contrast(self.case,self.live,self.parent.action,self.live_result,self.parent_result)

    def effect_of_edit(self):
        return Contrast(self.case,self.parent,self.live.action,self.parent_result,self.live_result)


@dataclass(frozen=True)
class Narrow:
    edit: object
    boundary: Boundary
    side: int

    @property
    def at(self):
        return self.edit.at

    @property
    def merit(self):
        return self.edit.merit

    @property
    def replacement(self):
        return self.edit.replacement

    def fits(self,t,x,action):
        return self.edit.fits(t,x,action) and self.boundary.branch(x)==self.side


def narrowed(current,link,rechecks):
    rows=[f.effect_of_edit() for f in rechecks]
    guess=induce(rows)
    if guess is None:
        return None,None
    scores=tuple(merit([f for f in rows if guess.gate.branch(f.visit.x)==s]) for s in (0,1))
    winning=tuple(j for j,v in enumerate(scores) if v>0)
    if len(winning)!=1:
        return None,None
    old=current.layers[-1][0]
    branch=winning[0]
    return Policy((*link.parent.layers,(Narrow(old,guess.gate,branch),))),guess


def query_priority(choices,reviewed,known):
    """Informed by the actual failed outcome, never by an unexecuted parent."""
    actual=[p.live.x for p in reviewed]+list(known)
    all_x=actual+[site.x for _,site,_ in choices]
    width=[max(v)-min(v) or 1 for v in zip(*all_x)]
    ranks={}
    for id,site,result in choices:
        sample=[p.possible_recovery() for p in reviewed if p.live_result==result]
        m,info=estimate(sample)
        distance=min((sum(abs(x-y)/w for x,y,w in zip(site.x,k,width)) for k in actual),default=0)
        ranks[id]=max(0,m)+info,distance
    return ranks


def select(profiles,paid,priority):
    """No scalar reward; cost only breaks ties between identical goals."""
    reference=profiles["current"]
    good=tuple(name for name,goals in profiles.items() if name!="current" and dominates(goals,reference))
    front=tuple(k for k in good if not any(dominates(profiles[j],profiles[k]) for j in good))
    equal={}
    for k in front:
        goals=profiles[k]
        if goals not in equal or paid[k]<paid[equal[goals]]:
            equal[goals]=k
    role=next((k for k in priority if k in equal.values()),"current")
    return dict(role=role,admissible=good,frontier=front,profiles=profiles,steps=paid,priority=priority)
