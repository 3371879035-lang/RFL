"""Choose an opening by what the agent can really do after its observed response."""
from dataclasses import asdict,dataclass

from rfl_applicability import sign
from rfl_calibration import distance,width
from rfl_live_response import Opening,Reply,Response,Responses,measured_output
from rfl_sequences import Program


MODES=("fixed_live","direct_live","joint_plan","joint_live")


@dataclass(frozen=True)
class Branch:
    ending: int                  # What happened when only the opening was changed.
    reply: Reply | None           # No continuation exists if that run ended already.


@dataclass(frozen=True)
class Menu:
    root: int
    opening: Opening              # The inherited opening advises a site, not the answer.
    branches: tuple[Branch,...]   # Four actual opening attempts.


def retested(r, intent):
    return r.follow_result if intent.action is None else r.alternatives[intent.action]


@dataclass(frozen=True)
class Evidence:
    root: int
    scores: tuple
    selected: tuple


class Practice:
    def __init__(self,menus,n):
        self.menus=tuple(menus)
        self.scale=width([m.opening.x for m in self.menus])
        self.n=n
        self.rows=tuple(tuple(m.branches[j].reply for m in self.menus if m.branches[j].reply)
                        for j in range(4))
        self.full=tuple(Responses(q,n) for q in self.rows)
        self.evidence=tuple(self._compare(m) for m in self.menus)
        self.cache={}

    def _compare(self,menu):
        y0=menu.branches[menu.opening.was].ending
        scores=[[],[],[]]
        action=[]
        for a,b in enumerate(menu.branches):
            y=b.ending
            p=u=None
            if b.reply is not None:
                r=b.reply
                # The actual whole root is held out, across both action stages.
                training=Responses((v for v in self.rows[a] if v.root!=menu.root),self.n)
                p=training.read("plan",r.frame.first)
                u=training.read("live",r.frame.first,r.frame)
                z0,zp,zu=y,retested(r,p),retested(r,u)
            else:
                z0=zp=zu=y
            for row,z in zip(scores,(z0,zp,zu)):
                row.append(sign(z,y0))
            action.append((None if p is None else p.action,None if u is None else u.action))
        return Evidence(menu.root,tuple(map(tuple,scores)),tuple(action))

    def tail(self,kind,first,where=None):
        return self.full[first.tried].read(kind,first,where)

    def values(self,o):
        if o in self.cache:
            return self.cache[o]
        d=lambda p:distance(o.x,p.opening.x,self.scale)/len(o.x)+(p.opening.was!=o.was)
        near=sorted((d(m),m.root,e) for m,e in zip(self.menus,self.evidence))[:self.n]
        norm=1+sum(1/(1+gap) for gap,_,_ in near)
        scores=[tuple(sum(e.scores[k][a]/(1+gap) for gap,_,e in near)/norm for a in range(4))
                for k in range(3)]
        # Original action plus ordinary continuation is exactly the no-change option.
        direct=list(scores[0])
        direct[o.was]=0.
        result=tuple(direct),scores[1],scores[2],tuple(r for _,r,_ in near)
        self.cache[o]=result
        return result

    def propose(self,mode,o):
        direct,plan,live,roots=self.values(o)
        which="plan" if mode=="joint_plan" else "live"
        dynamic=plan if which=="plan" else live
        # Fixing the opening is an authentic control, not a weak continuation.
        if mode=="fixed_live":
            chosen=o.tried
        elif not roots:
            chosen=o.tried
        else:
            def score(a):
                v=direct[a] if mode=="direct_live" else max(direct[a],dynamic[a])
                return v,a==o.tried,a==o.was,-a
            chosen=max(range(4),key=score)
        continue_=dynamic[chosen]>direct[chosen] if mode!="fixed_live" else bool(roots)
        return dict(action=chosen,continue_=continue_,tail=which,origin=roots,first_only=direct,
                    sealed=plan,reactive=live)


@dataclass(frozen=True)
class ConcreteTrial(Program):
    backbone: object
    tick: int
    a1: int
    a2: int | None

    def action(self,t,x,base,prefix):
        if t==self.tick:
            return self.a1
        if t==self.tick+1 and self.a2 is not None:
            return self.a2
        return self.backbone.action(t,x,base,prefix)


@dataclass(frozen=True)
class OptionActor(Program):
    first: object
    mode: str
    book: Practice

    @property
    def backbone(self):
        return self.first.backbone

    def decide(self,t,x,base,prefix,commit):
        a=self.backbone.action(t,x,base,prefix)
        if commit is None:
            hint=self.first.action(t,x,base,prefix)
            if hint==a:
                return a,None
            opening=Opening(t,a,hint,tuple(x))
            proposal=self.book.propose(self.mode,opening)
            chosen=Opening(t,a,proposal["action"],tuple(x))
            planned=None
            if proposal["continue_"] and proposal["tail"]=="plan":
                planned=asdict(self.book.tail("plan",chosen))
            return chosen.tried,dict(kind="opening",tick=t,opening=asdict(opening),chosen=asdict(chosen),
                                      proposal=proposal,planned=planned,action=chosen.tried)
        if t!=commit["tick"]+1:
            return a,None
        o=commit["chosen"]
        first=Opening(o["tick"],o["was"],o["tried"],tuple(o["x"]))
        r=Response(first,tuple(x),a,measured_output(prefix[-1]))
        if not commit["proposal"]["continue_"]:
            read=None
        elif commit["proposal"]["tail"]=="plan":
            read=commit["planned"]
        else:
            read=asdict(self.book.tail("live",first,r))
        action=a if read is None or read["action"] is None else read["action"]
        return action,dict(kind="response",tick=t,frame=asdict(r),read=read,base=a,action=action)
