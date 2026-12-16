"""A live, pausable dispatch session. Hypothesis code gets only public reached frames."""
from dataclasses import asdict

from dispatch import H, baseline, plant
from port import Run, Step
from rfl_decisions import Visit


class Session:
    def __init__(self,spec,policy,override):
        self.spec,self.policy,self.override = spec,policy,override
        self.work = [n for _,_,n in spec.jobs]
        self.heat = spec.initial_heat
        self.timely = self.intact = True
        self.trace = []

    @property
    def live(self):
        return len(self.trace)<H and any(self.work)

    def inspect(self):
        if not self.live:
            return None
        m,work,heat,t = self.spec,self.work,self.heat,len(self.trace)
        ready = sorted((j for j,(r,_,_) in enumerate(m.jobs) if r<=t and work[j]),
                       key=lambda j:(m.jobs[j][1],j))
        job = ready[0] if ready else -1
        ahead = min((r-t for r,_,_ in m.jobs if r>t),default=H+1)
        x = (t,heat,m.intake,max(-2,m.jobs[job][1]-t) if ready else 0,
             work[job] if ready else 0,len(ready),sum(work[j] for j in ready),
             ahead,int(self.timely)+2*int(self.intact))
        base = baseline(t,heat,m.intake,m.jobs,work,ready)
        a = self.override[1] if self.override is not None and self.override[0]==t else self.policy.action(t,x,base)
        return Visit(t,x,base,a),job

    def step(self):
        at,job = self.inspect()
        a = at.action
        sink,friction,short = self.spec.disturbances[at.t]
        made = min(a-int(a==3 and short),self.work[job]) if job>=0 else 0
        self.heat = max(0,self.heat+2*a-3-int(sink)+int(made>0 and friction))
        broken = bool(made and self.heat>self.spec.cutoff)
        if job>=0:
            self.work[job] -= made
        missed = any(left and due==at.t+1 for left,(_,due,_) in zip(self.work,self.spec.jobs))
        self.intact &= not broken
        self.timely &= not missed
        self.trace.append(Step(at,job,made,self.heat,broken,missed,tuple(self.work)))

    def pause(self,at):
        while self.live and len(self.trace)<at:
            self.step()
        frame = self.inspect()
        return len(self.trace), frame[0] if frame else None

    def finish(self):
        while self.live:
            self.step()
        return Run(int(self.timely and not any(self.work))+2*int(self.intact),tuple(self.trace))


class Arena:
    def __init__(self,seed):
        self.seed = seed
        self.specs = {}

    def allocate(self,start,n,region):
        roots = tuple(range(start,start+n))
        for r in roots:
            self.specs[r] = plant(self.seed,r,region)
        return roots

    def session(self,root,policy,override=None):
        return Session(self.specs[root],policy,override)

    def archive(self):
        return {r:asdict(s) for r,s in self.specs.items()}
