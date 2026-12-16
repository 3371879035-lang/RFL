"""A continuation can read the actual response to an earlier action in this episode."""
from dataclasses import asdict,dataclass

from rfl_applicability import sign
from rfl_calibration import distance,width
from rfl_sequences import Program


@dataclass(frozen=True)
class Opening:
    tick: int
    was: int
    tried: int
    x: tuple


@dataclass(frozen=True)
class Response:
    first: Opening
    current: tuple
    base_action: int
    measured: tuple


@dataclass(frozen=True)
class Reply:
    root: int
    frame: Response
    follow_result: int
    alternatives: tuple


@dataclass(frozen=True)
class Intent:
    action: int | None  # None means continue ordinary policy, not end the episode.
    values: tuple
    nearest: tuple


def first_edit(backbone,prefix):
    for i,p in enumerate(prefix):
        at=p.at
        base=backbone.action(at.t,at.x,at.base,prefix[:i])
        if base!=at.action:
            return Opening(at.t,base,at.action,tuple(at.x))
    return None


def measured_output(step):
    # The action has already happened. No latent world parameters or other branch.
    return (step.made,step.heat-step.at.x[1],int(step.damaged),int(step.missed))


class Responses:
    def __init__(self,rows,n):
        self.rows=tuple(rows)
        self.n=n
        self.widths=tuple(width([extract(r) for r in self.rows]) for extract in (
            lambda r:r.frame.first.x,
            lambda r:r.frame.current,
            lambda r:r.frame.measured))
        self.cache={}

    def read(self,mode,first,frame=None):
        k=(mode,first,None if mode=="plan" else frame.current,
           None if mode!="live" else frame.measured,
           None if mode=="plan" else frame.base_action)
        if k in self.cache:
            return self.cache[k]
        def d(a,b,i):
            return distance(a,b,self.widths[i])/len(a)
        def measure(p):
            r=p.frame
            delta=d(first.x,r.first.x,0)+(first.was!=r.first.was)+(first.tried!=r.first.tried)
            if mode!="plan":
                delta+=d(frame.current,r.current,1)+(frame.base_action!=r.base_action)
            if mode=="live":
                delta+=d(frame.measured,r.measured,2)
            return delta
        rows=sorted((measure(p),i,p) for i,p in enumerate(self.rows))[:self.n]
        mass=1+sum(1/(1+gap) for gap,_,_ in rows)
        values=tuple(sum(sign(p.alternatives[a],p.follow_result)/(1+gap) for gap,_,p in rows)/mass
                     for a in range(4))
        useful=tuple((v,a) for a,v in enumerate(values)
                     if mode=="plan" or a!=frame.base_action)
        best,a=max(useful,default=(0.,None))
        intent=Intent(a if best>0. else None,values,tuple(r.root for _,_,r in rows))
        self.cache[k]=intent
        return intent


@dataclass(frozen=True)
class TestContinuation(Program):
    first: object
    tick: int
    alternative: int

    def action(self,t,x,base,prefix):
        if t==self.tick:
            return self.alternative
        return self.first.action(t,x,base,prefix)


@dataclass(frozen=True)
class Responder(Program):
    first: object
    mode: str
    book: Responses

    def decide(self,t,x,base,prefix,prepared):
        backbone=self.first.backbone
        default=backbone.action(t,x,base,prefix)
        began=first_edit(backbone,prefix)
        if began is None:
            a=self.first.action(t,x,base,prefix)
            if a==default:
                return a,None
            leader=Opening(t,default,a,tuple(x))
            plan=self.book.read("plan",leader) if self.mode=="plan" else None
            return a,dict(kind="opening",tick=t,opening=asdict(leader),
                          planned=asdict(plan) if plan else None,action=a)
        if t!=began.tick+1:
            return default,None
        frame=Response(began,tuple(x),default,measured_output(prefix[-1]))
        if self.mode=="plan":
            intent=prepared
        else:
            intent=asdict(self.book.read(self.mode,began,frame))
        action=default if intent["action"] is None else intent["action"]
        return action,dict(kind="reaction",tick=t,seen=asdict(frame),mode=self.mode,
                           intent=intent,base=default,action=action)

    def action(self,t,x,base,prefix):
        opening=first_edit(self.first.backbone,prefix)
        prepared=asdict(self.book.read("plan",opening)) if opening and self.mode=="plan" else None
        return self.decide(t,x,base,prefix,prepared)[0]
