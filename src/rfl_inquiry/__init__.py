"""Spend a physical inquiry on a new explanation or on where an existing one applies."""
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Query:
    root: int
    context: object
    nominal: int
    loss_proximity: float


def legal_feedback(y):
    return tuple(z for z in (-1,0,1) if (z>=0 or y!=0) and (z<=0 or y!=3))


def effect_of_question(belief, rivals, supported, nominal):
    """Change to the best supported decision, averaged over possible actual signs."""
    old=max(rivals,belief.mean) if supported else rivals
    net=belief.mass[2]-belief.mass[0]
    feasible=legal_feedback(nominal)
    weights=[belief.mass[z+1] for z in feasible]
    total=sum(weights)
    after=[max(rivals,(net+z)/(belief.size+1)) if supported or z==1 else rivals for z in feasible]
    return sum(w*abs(y-old) for w,y in zip(weights,after))/total


def requested(mode,seed,i,n):
    start=("validate","seek") if seed%2==0 else ("seek","validate")
    if mode=="adaptive":
        return None
    if mode=="alternating":
        return start[i%2]
    return start[int(i>=(n+1)//2)]


def plan(remaining,scope,rows,by_site,mode,seed,i,n,window):
    known=scope.keys()
    frames={a:[] for a in ("seek","validate")}
    opening={a:[] for a in frames}
    for r in remaining:
        options={a:[] for a in frames}
        for q in rows[r]:
            if q.context.key in known:
                options["validate"].append(q)
            elif q.loss_proximity>0:
                options["seek"].append(q)
        for a,choices in options.items():
            if choices and len(frames[a])<window:
                frames[a].append(r)
                opening[a].extend(choices)
        if all(len(s)==window for s in frames.values()):
            break
    want=requested(mode,seed,i,n)
    choices=(want,) if want is not None and opening[want] else tuple(opening)
    consult={}
    best={}

    def get(q):
        if q not in consult:
            consult[q]=scope.consult(q)
        return consult[q]

    for a in choices:
        ranking=[]
        for q in opening[a]:
            p=q.context
            k=p.key
            rival=max((get(other).mean for other in by_site[q.root,k.t]
                       if other.key!=k and other.key in known),default=0.)
            rival=max(0.,rival)
            b=get(p)
            impact=effect_of_question(b,rival,a=="validate",q.nominal)
            u=Random(seed*733+929*i+q.root*10039+k.t*617+k.try_*8317).random()
            rank=impact,-b.size,q.loss_proximity,u
            # No unseen terminal is stored: b, rival and impact are only forecasts.
            ranking.append((rank,q,a,b,rival))
        if ranking:
            best[a]=max(ranking,key=lambda v:v[0])
    rank,q,family,b,rival=max(best.values(),key=lambda v:v[0])
    return q,family,dict(requested=want,roots_by_family={a:tuple(s) for a,s in frames.items()},
                         mass=b.mass,from_roots=b.from_roots,to_roots=b.to_roots,
                         impact=rank[0],backup_mean=rival)
