"""Before paying for feedback, ask which previously reached decisions it might change."""
from collections import defaultdict
from dataclasses import dataclass
from random import Random

from rfl_calibration import distance,width
from rfl_inquiry import effect_of_question,legal_feedback
from rfl_scope_learning import Context,EditKey


@dataclass(frozen=True)
class Site:
    t: int
    was: int
    x: tuple
    lineage: tuple

    def at(self,key):
        return Context(key,self.x,self.lineage)


def add_weight(context,proposal,origin,destination,n):
    # Shared geometry for all three possible signs; no signed record is manufactured.
    scale=width([r.context.x for r in (*origin,*destination)]+[proposal.x,context.x])
    def d(r):
        return distance(context.x,r.x,scale)+sum(i!=j for i,j in zip(context.lineage,r.lineage))
    o=sorted((d(r.context),i,r.state) for i,r in enumerate(origin))[:n]
    q=[(d(r.context),i,r.state) for i,r in enumerate(destination)]
    q.append((d(proposal),len(q),None))
    b=sorted(q)[:n]
    first=[1/3]*3
    ow=max(1.,sum(1/(1+l) for l,_,_ in o))
    for l,_,z in o:
        first[1+z]+=(1/(1+l))/ow
    return tuple(first),tuple((1/(1+l),z) for l,_,z in b)


def with_sign(weights,z):
    next_=list(weights[0])
    for w,known in weights[1]:
        next_[1+(z if known is None else known)]+=w
    return (next_[2]-next_[0])/sum(next_)


class Prepared:
    def __init__(self,scope,ordinary):
        self.scope=scope
        self.total=len(ordinary)
        self.known=scope.keys()
        self.active=defaultdict(list)
        self.origin=defaultdict(list)
        self.destination=defaultdict(list)
        for r in scope.origin:
            self.origin[r.context.key].append(r)
        for r in scope.destination:
            self.destination[r.context.key].append(r)
        offers=defaultdict(list)
        for key in sorted(self.known):
            offers[key.t,key.was].append(key)
        for root,trace in ordinary.items():
            for s in trace:
                guesses=tuple((scope.consult(s.at(k)).mean,k) for k in offers[s.t,s.was])
                current=max(guesses,default=(0.,None))
                first=current[1] if current[0]>0 else None
                self.active[s.t,s.was].append((root,s,guesses,first))
                if first is not None:
                    break

    def reach(self,q,belief):
        context=q.context
        k=context.key
        origin=self.origin.get(k,())
        dest=self.destination.get(k,())
        paths=self.active[k.t,k.was]
        legal=legal_feedback(q.nominal)
        probs=[belief.mass[z+1] for z in legal]
        mass=sum(probs)
        score,flips,affected=0.,0.,[]
        for root,s,old,prior in paths:
            b,other=max((o for o in old if o[1]!=k),default=(0.,None))
            if b<=0:
                b,other=0.,None
            weights=add_weight(s.at(k),context,origin,dest,self.scope.n)
            changed=False
            for z,p in zip(legal,probs):
                if k not in self.known and z!=1:
                    continue
                m=with_sign(weights,z)
                accept=m>0 and (m>b or (m==b and other is not None and k>other))
                later=k if accept else other
                if later!=prior:
                    changed=True
                    score+=p/mass*abs(m-b)
                    flips+=p/mass
            if changed:
                affected.append(root)
        return dict(impact=score/self.total,switch=flips/self.total,matched=len(paths),could_change=tuple(affected))


def pick(remaining,scope,rows,points,ordinary,seed,slot,n,window):
    prepared=Prepared(scope,ordinary)
    known=prepared.known
    offered={a:[] for a in ("validate","seek")}
    roots={a:[] for a in offered}
    for r in remaining:
        opts={a:[] for a in offered}
        for q in rows[r]:
            if q.context.key in known:
                opts["validate"].append(q)
            elif q.loss_proximity>0:
                opts["seek"].append(q)
        for a,qs in opts.items():
            if qs and len(roots[a])<window:
                roots[a].append(r)
                offered[a].extend(qs)
        if all(len(k)==window for k in roots.values()):
            break
    looked=[]
    cache={}
    def read(v):
        if v not in cache:
            cache[v]=scope.consult(v)
        return cache[v]
    for a,qs in offered.items():
        for q in qs:
            p=q.context
            k=p.key
            b=read(p)
            rival=max(0.,max((read(x).mean for x in points[q.root,k.t]
                            if x.key!=k and x.key in known),default=0.))
            local=effect_of_question(b,rival,a=="validate",q.nominal)
            tie=Random(seed*733+929*slot+q.root*10039+k.t*617+k.try_*8317).random()
            native=(local,-b.size,q.loss_proximity,tie)
            projection=prepared.reach(q,b)
            looked.append((q,a,native,(projection["impact"],projection["switch"],*native),
                           projection,b,rival))
    q,a,rank,_,p,b,rival=max(looked,key=lambda v:v[3])
    q0,a0,n0,_,p0,_,_=max(looked,key=lambda v:v[2])
    return q,a,dict(requested=None,roots_by_family={k:tuple(v) for k,v in roots.items()},
                    mass=b.mass,from_roots=b.from_roots,to_roots=b.to_roots,
                    impact=rank[0],backup_mean=rival,projected=p,
                    local_case=q0.root, local_context=q0.context,local_family=a0,local_projection=p0)
