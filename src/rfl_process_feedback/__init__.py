"""Use real intermediate measurements to test competing local process explanations."""
from collections import defaultdict
from dataclasses import asdict,dataclass
from math import log,prod

from rfl_adaptive_practice import observations
from rfl_calibration import distance,width
from rfl_live_response import Intent,Opening,Response,measured_output
from rfl_option_opening import OptionActor
from rfl_revision import response_context,sigmoid


CHANNELS=("work","heat","damage")
OUTCOMES=(tuple(range(4)),tuple(range(-4,5)),(0,1))


@dataclass(frozen=True)
class StepFact:
    root: int
    time: int
    x: tuple
    action: int
    signals: tuple


def read_step(root,step):
    at=step["at"]
    return StepFact(root,at["t"],tuple(at["x"]),at["action"],
                    (step["made"],step["heat"]-at["x"][1],int(step["damaged"])))


class StepEvidence:
    def __init__(self,rows,n):
        self.by_action=defaultdict(list)
        for v in rows:
            self.by_action[v.action].append(v)
        self.width={a:width([v.x for v in seq]) for a,seq in self.by_action.items()}
        self.n=n
        self.cache={}

    def local(self,x,a,exclude):
        k=x,a,exclude
        if k not in self.cache:
            scale=self.width.get(a,())
            ranking=sorted((distance(x,v.x,scale)/len(x),-i,v) for i,v in enumerate(self.by_action.get(a,()))
                           if v.root!=exclude)
            roots=set()
            selected=[]
            for d,_,r in ranking:
                if r.root not in roots:
                    selected.append((1/(1+d),r))
                    roots.add(r.root)
                if len(selected)==self.n:
                    break
            self.cache[k]=tuple(selected)
        return self.cache[k]


def categorical(rows,j,seen):
    values=OUTCOMES[j]
    counts=[1/len(values) for _ in values]
    for w,r in rows:
        # Condition each factor on the measurements already read in this response.
        # This is one joint probability, not three independent rewards.
        kernel=1/(1+sum(a!=b for a,b in zip(seen,r.signals)))
        counts[values.index(r.signals[j])]+=w*kernel
    mass=sum(counts)
    return tuple(value/mass for value in counts)


class Process:
    def __init__(self,inherited,recent,n):
        self.old=StepEvidence(inherited,n)
        self.fresh=StepEvidence(recent,n)

    def banks(self,x,a,exclude=None):
        return self.old.local(x,a,exclude),self.fresh.local(x,a,exclude)

    def opening(self,x,a,exclude=None):
        # A marginal discrepancy is only an experiment-planning score.
        old,new=self.banks(x,a,exclude)
        if not (old and new):
            return (0.,)*3
        return tuple(sum(abs(a-b) for a,b in zip(categorical(old,j,()),categorical(new,j,())))/2
                     for j in range(3))

    def observe(self,x,a,signals,exclude=None):
        old,new=self.banks(x,a,exclude)
        if not (old and new):
            return None
        indexes=tuple(v.index(k) for v,k in zip(OUTCOMES,signals))
        p=tuple(categorical(old,j,signals[:j])[idx] for j,idx in enumerate(indexes))
        q=tuple(categorical(new,j,signals[:j])[idx] for j,idx in enumerate(indexes))
        ratios=tuple(b/a for a,b in zip(p,q))
        alternatives=(*ratios,prod(ratios))
        # H_j changes only conditional relation j; H_joint changes all factors.
        # Their equal prior mixture is normalized, with every measurement counted once.
        update=sum(alternatives)/len(alternatives)
        return dict(archive=prod(p),alternative=prod(p)*update,
                    archive_factors=p,recent_factors=q,which=(*CHANNELS,"joint"),
                    ratios=alternatives,log_ratio=log(update),
                    old_roots=tuple(r.root for _,r in old),recent_roots=tuple(r.root for _,r in new),
                    measured=signals)


def conditional_tail(book,r,extra):
    if extra==0.:
        return book.tail("live",r.first,r)
    values=[]; seen=[]
    for a in range(4):
        if a==r.base_action:
            values.append(0.)
            seen.append(())
            continue
        _,old,new=book.split("second",r,a,None)
        if not (old and new):
            e=book.terminal_near(r,a)
        else:
            g=book.weights.read(*response_context(r,a))[2]
            w=sigmoid(g+extra)
            scale=lambda rows:sum(1/(1+d) for d,_,_ in rows)
            e0,e1=scale(old),scale(new)
            total=(1-w)*e0+w*e1
            measures=((d,v,group,denom) for rows,group,denom in ((old,1-w,e0),(new,w,e1))
                      if group>0. for d,_,v in rows)
            e=observations((((1+d)*denom/(group*total)-1),v.root,v.previous,v.ending)
                           for d,v,group,denom in measures)
        values.append(e.mean)
        seen.append(e.roots)
    best,a=max((v,a) for a,v in enumerate(values) if a!=r.base_action)
    return Intent(a if best>0. else None,tuple(values),seen[a] if best>0. else ())


@dataclass(frozen=True)
class LiveProcessActor(OptionActor):
    process: Process
    instant: bool

    def decide(self,t,x,base,prefix,commit):
        action,event=super().decide(t,x,base,prefix,commit)
        if event is None or event["kind"]!="response" or not commit["proposal"]["continue_"]:
            return action,event
        x0=commit["chosen"]
        first=Opening(x0["tick"],x0["was"],x0["tried"],tuple(x0["x"]))
        signal=measured_output(prefix[-1])
        arrived=self.process.observe(first.x,first.tried,signal[:3])
        if arrived is not None:
            event["process"]=arrived
            event["without_immediate"]=action
            if self.instant:
                r=Response(first,tuple(x),event["base"],signal)
                read=conditional_tail(self.book,r,arrived["log_ratio"])
                event["read"]=asdict(read)
                action=event["base"] if read.action is None else read.action
                event["action"]=action
        return action,event
