"""Propose a real third intervention from actual local effects and whole feedback."""
from collections import defaultdict
from dataclasses import dataclass

from rfl_decisions import Contrast, Policy
from rfl_hypotheses import induce,merit
from rfl_practice import Boundary


@dataclass(frozen=True)
class Local:
    case: int
    x: tuple
    action: int
    effect: tuple


def make_local(case,step):
    v=step["at"]
    return Local(case,tuple(v["x"]),v["action"],(step["made"],v["x"][1]-step["heat"]))


def forecasts(library,site,old1,old2,alternatives,neighbors):
    """These are proxy predictions using only executed first responses, not endpoints."""
    known={}
    for row in library:
        known.setdefault((row.case,row.x,row.action),row)
    contexts=[r.x for r in known.values()]+[site.x]
    xranges=[max(g)-min(g) or 1 for g in zip(*contexts)]
    effects=[r.effect for r in known.values()]+[old1.effect,old2.effect]
    scales=[max(g)-min(g) or 1 for g in zip(*effects)]
    target=tuple(max(a,b) for a,b in zip(old1.effect,old2.effect))
    info={}
    for a in alternatives:
        rows=[(sum(abs(p-q)/d for p,q,d in zip(row.x,site.x,xranges)),row)
              for row in known.values() if row.action==a]
        rows=sorted(rows,key=lambda x:x[0])[:neighbors]
        if rows:
            weights=[1/(1+d) for d,_ in rows]
            avg=tuple(sum(w*z.effect[j] for w,(_,z) in zip(weights,rows))/sum(weights)
                      for j in range(len(target)))
            deficit=tuple(max(0,(p-q)/w) for p,q,w in zip(target,avg,scales))
            info[a]=dict(neighbors=tuple((row.case,row.x[0]) for _,row in rows),estimate=avg,
                         gaps=deficit,rank=(max(deficit),sum(deficit)))
        else:
            info[a]=None
    return dict(target=target,action_models=info)


def action_hypothesis(details,random,rng):
    models=details["action_models"]
    if random or any(v is None for v in models.values()):
        return rng.choice(tuple(models))
    best=min(v["rank"] for v in models.values())
    return rng.choice([a for a,v in models.items() if v["rank"]==best])


@dataclass(frozen=True)
class Trio:
    pair: object
    third: object
    result: int

    def comparison(self):
        f=self.pair
        return Contrast(f.case,f.live,self.third.action,f.live_result,self.result)

    @property
    def improves_both(self):
        f=self.pair
        return (self.result & (f.parent_result|f.live_result))==(f.parent_result|f.live_result) and (
            self.result!=f.live_result and self.result!=f.parent_result)


def aligned_layers(current,parent):
    now=current.layers[-1]
    prefix=current.layers[:-1]
    if parent.layers==prefix:
        prior=()
    else:
        assert parent.layers and parent.layers[:-1]==prefix
        prior=parent.layers[-1]
    moments={e.at for e in (*now,*prior)}
    assert len(moments)==1
    return prefix,now,prior,next(iter(moments))


def applied(layer,t,x,a):
    options=[(e.merit,e.replacement) for e in layer if e.fits(t,x,a)]
    return max(options)[1] if options else a


@dataclass(frozen=True)
class Split:
    gate: Boundary
    side: int

    def allows(self,_t,x,_a):
        return self.gate.branch(x)==self.side


@dataclass(frozen=True)
class Route:
    moment: int
    current: tuple
    parent: tuple
    current_action: int
    parent_action: int
    split: Split | None

    def allows(self,t,x,a):
        return (self.moment==t and applied(self.current,t,x,a)==self.current_action
                and applied(self.parent,t,x,a)==self.parent_action
                and (self.split is None or self.split.allows(t,x,a)))


@dataclass(frozen=True)
class Mask:
    edit: object
    rule: object
    take: bool

    @property
    def at(self):
        return self.edit.at

    @property
    def merit(self):
        return self.edit.merit

    @property
    def replacement(self):
        return self.edit.replacement

    def fits(self,t,x,a):
        return self.edit.fits(t,x,a) and self.rule.allows(t,x,a)==self.take


@dataclass(frozen=True)
class NewAction:
    route: Route
    replacement: int
    merit: float

    @property
    def at(self):
        return self.route.moment

    def fits(self,t,x,a):
        return self.route.allows(t,x,a)


def narrow_policy(current,parent,pairs):
    prefix,now,prior,_=aligned_layers(current,parent)
    rows=[p.effect_of_edit() for p in pairs]
    guess=induce(rows)
    if guess is None:
        return None,None
    pos=[j for j in (0,1) if merit([r for r in rows if guess.gate.branch(r.visit.x)==j])>0]
    if len(pos)!=1:
        return None,None
    gate=Split(guess.gate,pos[0])
    layer=(*tuple(Mask(e,gate,True) for e in now),*tuple(Mask(e,gate,False) for e in prior))
    return Policy((*prefix,layer)),guess


def prepare_third(current,parent,trios):
    prefix,now,prior,t=aligned_layers(current,parent)
    groups=defaultdict(list)
    for x in trios:
        assert x.third.t==t
        key=(x.pair.live.action,x.pair.parent.action,x.third.action)
        groups[key].append(x)
    options=[]
    for (c,p,u),rows in sorted(groups.items()):
        outcomes=[r.comparison() for r in rows]
        guess=induce(outcomes)
        masks=[None] if guess is None else [Split(guess.gate,j) for j in (0,1)]
        for gate in masks:
            in_scope=[r for r in rows if gate is None or gate.allows(t,r.third.x,0)]
            wins=[r.pair.case for r in in_scope if r.improves_both]
            if not wins:
                continue
            strength=merit([r.comparison() for r in in_scope])
            if strength<=0:
                continue
            route=Route(t,now,prior,c,p,gate)
            layer=(*tuple(Mask(e,route,False) for e in now),NewAction(route,u,strength))
            actor=Policy((*prefix,layer))
            options.append(((strength,len(wins)),actor,dict(support=wins,scope=gate,actions=(c,p,u))))
    if not options:
        return None,None
    _,p,evidence=max(options,key=lambda x:x[0])
    return p,evidence
