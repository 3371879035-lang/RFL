"""Generate and verify intervention locations from returned trajectories."""
from dataclasses import dataclass
from random import Random

from rfl_applicability import neighbors, sign
from rfl_calibration import distance, width
from rfl_reopen import softened
from rfl_sequences import Program, beats, losses


def features(view, target, action):
    return (*view,*(int(bool(target&b)) for b in (1,2)),*(int(action==v) for v in range(4)))


@dataclass(frozen=True)
class Location:
    tick: int
    goal: int
    loss_tick: int
    state: tuple
    incumbent: int
    menu: tuple
    recurrence: tuple
    attention: float


@dataclass(frozen=True)
class Experience:
    root: int
    tick: int
    goal: int
    state: tuple
    incumbent: int
    action: int
    reference: tuple  # A, C, H, J, all physically completed
    choice: int

    @property
    def x(self):
        return features(self.state,self.goal,self.incumbent)

    @property
    def supported(self):
        return bool(self.choice&self.goal) and beats(self.choice,self.reference)


def locations(live, c, h, j):
    terminal=live["result"]
    g=3&~(terminal|h["result"]|j["result"]) if c["result"]!=3 else 0
    if not g:
        return ()
    trace=live["trace"]
    comparison=tuple(zip(("C","H","J"),(c,h,j)))
    distinct=[]
    for name,b in comparison:
        if b["trace"]!=trace and not any(b["trace"]==v["trace"] for _,v in distinct):
            distinct.append((name,b))
    seen=[(name,q["trace"],losses(q)) for name,q in distinct]
    scale=width([s["at"]["x"] for _,q in (("A",live),*comparison) for s in q["trace"]])
    proposals=[]
    for bit,fail in losses(live).items():
        if not g&bit:
            continue
        for t,s in enumerate(trace[:fail+1]):
            v=s["at"]
            x=tuple(v["x"])
            if not x[-1]&bit:
                continue
            used={v["action"]}
            for _,q in comparison:
                p=q["trace"]
                if t<len(p) and p[:t]==trace[:t] and tuple(p[t]["at"]["x"])==x:
                    used.add(p[t]["at"]["action"])
            menu=tuple(v for v in range(4) if v not in used)
            if not menu:
                continue
            support=[]
            for name,seq,bad in seen:
                if bit in bad and t<=bad[bit] and seq[t]["at"]["action"]==v["action"]:
                    support.append((name,bad[bit],distance(x,seq[t]["at"]["x"],scale)))
            rank=(1+sum(1/(1+d+abs(old-fail)) for _,old,d in support))/(1+fail-t)
            proposals.append(Location(t,bit,fail,x,v["action"],menu,tuple(support),rank))
    return tuple(proposals)


def draw(key, known, n, query):
    chosen=neighbors(known,"x",query,n)
    yes=sum(w for w,r in chosen if r.supported)
    no=sum(w for w,r in chosen if not r.supported)
    return dict(roots=tuple(r.root for _,r in chosen),yes=yes,no=no,
                flat=Random(key).betavariate(1,1),
                learned=Random(key).betavariate(1+yes,1+no))


def announce(sites,records,mode,key,n):
    readings=[]
    for z in sites:
        v=draw(key*173+257*z.tick+1271*z.goal,records,n,features(z.state,z.goal,z.incumbent))
        readings.append(v)
    order=list(range(len(sites)))
    fixed=max(order,key=lambda i:readings[i]["flat"])
    no_archive=max(order,key=lambda i:sites[i].attention*readings[i]["flat"])
    inferred=max(order,key=lambda i:sites[i].attention*readings[i]["learned"])
    take=fixed if mode=="uniform_place" else inferred
    s=sites[take]
    decision={}
    for a in s.menu:
        decision[a]=draw(key*41941+71*a+16907*s.tick,
                      [q for q in records if q.action==a],n,features(s.state,s.goal,s.incumbent))
    a=max(s.menu,key=lambda a:decision[a]["learned"])
    return s,a,dict(index=take,unconditioned=fixed,without_experience=no_archive,site_readings=readings,action_readings=decision)


@dataclass(frozen=True)
class Intervention(Program):
    backbone: object
    where: Location
    new_action: int

    def action(self,t,x,base,prefix):
        a=self.backbone.action(t,x,base,prefix)
        if t==self.where.tick and a==self.where.incumbent:
            return self.new_action
        return a


@dataclass(frozen=True)
class Mended(Program):
    backbone: object
    experience: tuple[Experience,...]

    def alternatives(self,t,x,inc):
        rows=tuple(r for r in self.experience if r.tick==t and r.incumbent==inc)
        scores={}
        for a in sorted({r.action for r in rows if r.supported}):
            book=[r for r in rows if r.action==a]
            focus=neighbors(book,"state",x,self.backbone.memory.n)
            scores[a]=softened(focus,lambda q:sign(q.choice,q.reference[0]))
        return scores

    def action(self,t,x,base,prefix):
        expected=self.backbone.action(t,x,base,prefix)
        scores=self.alternatives(t,x,expected)
        if not scores:
            return expected
        if any(s.at.action!=self.backbone.action(s.at.t,s.at.x,s.at.base,prefix[:i]) for i,s in enumerate(prefix)):
            return expected
        best=max(scores,key=lambda a:scores[a])
        return best if scores[best]>0 else expected
