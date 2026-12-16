"""Calibrate the reply to a question without writing predicted replies into memory."""
from collections import Counter
from dataclasses import asdict, dataclass
from random import Random

from rfl_future_use import Prepared, add_weight, with_sign
from rfl_inquiry import legal_feedback
from rfl_scope_learning import EditKey


MODES=("flat","history","online")


@dataclass(frozen=True)
class Reply:
    nominal: int
    family: str
    key: EditKey
    sign: int


class Counts:
    def __init__(self, observations=()):
        self.all=Counter()
        self.exact=Counter()
        for r in observations:
            self.observe(r)

    def observe(self,r):
        self.all[r.nominal,r.family,r.sign]+=1
        self.exact[r.nominal,r.family,r.key,r.sign]+=1

    def other(self,nominal,family,key,legal):
        return tuple(self.all[nominal,family,z]-self.exact[nominal,family,key,z] for z in legal)


def forecast(b,q,family,history,recent,prior_strength):
    legal=legal_feedback(q.nominal)
    k=q.context.key
    old=history.other(q.nominal,family,k,legal)
    new=recent.other(q.nominal,family,k,legal)
    prior=tuple((s+1/len(legal))/(sum(old)+1) for s in old)
    prior_now=tuple((prior_strength*p+s)/(prior_strength+sum(new)) for p,s in zip(prior,new))
    evidence=tuple(b.mass[z+1]-1/3 for z in legal)
    flat=tuple(b.mass[z+1] for z in legal)
    historic=tuple(e+p for e,p in zip(evidence,prior))
    online=tuple(e+p for e,p in zip(evidence,prior_now)) if any(new) else historic
    return legal,dict(zip(MODES,(flat,historic,online))),old,new


def responses(prepared,q,legal):
    """Per public reached trace, preserve the actual possible first-edit changes."""
    context=q.context
    k=context.key
    rows=[]
    paths=prepared.active[k.t,k.was]
    for root,s,old,prior in paths:
        b,other=max((o for o in old if o[1]!=k),default=(0.,None))
        if b<=0:
            b,other=0.,None
        weights=add_weight(s.at(k),context,prepared.origin.get(k,()),
                           prepared.destination.get(k,()),prepared.scope.n)
        deltas=[]
        for i,z in enumerate(legal):
            if k not in prepared.known and z!=1:
                continue
            m=with_sign(weights,z)
            accept=m>0 and (m>b or (m==b and other is not None and k>other))
            if (k if accept else other)!=prior:
                deltas.append((i,abs(m-b)))
        if deltas:
            rows.append((root,tuple(deltas)))
    return rows,len(paths)


def projects(rows,matched,weights,total):
    mass=sum(weights)
    p=tuple(w/mass for w in weights)
    score,flips=0.,0.
    for _,deltas in rows:
        for i,v in deltas:
            score+=p[i]*v
            flips+=p[i]
    return dict(impact=score/total,switch=flips/total,matched=matched,
                could_change=tuple(r for r,_ in rows))


def probabilities(legal,weights):
    mass=sum(weights)
    return tuple(weights[legal.index(z)]/mass if z in legal else 0. for z in (-1,0,1))


def pick(remaining,scope,rows,points,ordinary,seed,slot,window,history,recent,mode,prior_strength):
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
        if all(len(v)==window for v in roots.values()):
            break
    read={}
    best={}

    def consult(q):
        if q not in read:
            read[q]=scope.consult(q)
        return read[q]

    for a,qs in offered.items():
        for q in qs:
            k=q.context.key
            b=consult(q.context)
            rival=max(0.,max((consult(x).mean for x in points[q.root,k.t]
                              if x.key!=k and x.key in known),default=0.))
            old=max(rival,b.mean) if a=="validate" else rival
            net=b.mass[2]-b.mass[0]
            legal,masses,h,n=forecast(b,q,a,history,recent,prior_strength)
            after=[abs(max(rival,(net+z)/(b.size+1))-old) if a=="validate" or z==1 else 0.
                   for z in legal]
            rows_,matched=responses(prepared,q,legal)
            tie=Random(seed*733+929*slot+q.root*10039+k.t*617+k.try_*8317).random()
            ranks={}
            for u,w in masses.items():
                p=projects(rows_,matched,w,prepared.total)
                local=sum(v*x for v,x in zip(w,after))/sum(w)
                ranks[u]=(p["impact"],p["switch"],local,-b.size,q.loss_proximity,tie),p
            for u,(rank,p) in ranks.items():
                if u not in best or rank>best[u][0]:
                    best[u]=(rank,q,a,p,b,rival,legal,masses,h,n)
    _,q,a,p,b,rival,legal,masses,h,n=best[mode]
    shadows={u:dict(case=v[1].root,context=asdict(v[1].context),family=v[2]) for u,v in best.items()}
    info=dict(roots_by_family=roots,mass=b.mass,from_roots=b.from_roots,to_roots=b.to_roots,
              backup_mean=rival,projected=p,history_other=h,recent_other=n,legal=legal,
              forecast={u:probabilities(legal,m) for u,m in masses.items()},shadows=shadows)
    return q,a,info
