"""Action readouts from matched ordinary and recurrent experience. No weight fitting."""
from collections import defaultdict
from dataclasses import dataclass

from rfl_calibration import distance,width


@dataclass(frozen=True)
class Evidence:
    root: int
    prior: int
    goal: int
    tried: int
    state: tuple
    response: tuple
    value: int


def subset_value(before,after):
    return int(after!=before and before&after==before)-int(before&after!=before)


def measurement(step):
    return step.made,step.heat-step.at.x[1],int(step.damaged),int(step.missed)


def arrived(x,origin,entry_step,recent):
    t,a,b,g=origin
    # Proposal metadata and real step responses. No future-loss time is a feature.
    return (*x,x[0]-t,a,b),(*measurement(entry_step),*measurement(recent))


class Book:
    def __init__(self,rows,n,include_response):
        self.rows=tuple(rows)
        self.n=n
        self.include_response=include_response
        self.data=defaultdict(list)
        self.cache={}
        for r in self.rows:
            self.data[r.prior,r.goal,r.tried].append(r)
        self.scales={k:width([self.view(r.state,r.response) for r in seq])
                     for k,seq in self.data.items()}

    def view(self,state,response):
        return (*state,*response) if self.include_response else state

    def estimate(self,x,a,b,g,response,exclude=None):
        key=(x,a,b,g,response,exclude)
        if key not in self.cache:
            k=a,g,b
            scale=self.scales.get(k,())
            z=self.view(x,response)
            guesses=sorted((distance(z,self.view(r.state,r.response),scale)/len(z),i,r)
                           for i,r in enumerate(self.data.get(k,())) if r.root!=exclude)
            sumw,weighted=0.,0.
            roots={}
            for gap,_,r in guesses:
                if r.root in roots:
                    continue
                w=1/(1+gap)
                sumw+=w
                weighted+=w*r.value
                roots[r.root]=None
                if len(roots)==self.n:
                    break
            self.cache[key]=weighted/(1+sumw),tuple(roots)
        return self.cache[key]

    def best(self,x,a,goals,response):
        chosen=None
        rank=0.
        for g in (1,2):
            if not goals&g:
                continue
            for b in range(4):
                if b==a:
                    continue
                v,roots=self.estimate(x,a,b,g,response)
                if v>rank:
                    rank=v
                    chosen=(b,g,v,roots)
        return chosen


def entry_records(root,frame,a,b,g,old_lost,new_lost):
    # Save the immediate target without newly losing a different one. Terminal
    # outcome evidence belongs to the continuation and whole-program trials.
    e=subset_value(frame[-1]&~old_lost,frame[-1]&~new_lost)
    return Evidence(root,a,g,b,frame,(),e if (old_lost|new_lost)&g else min(e,0))


def loss_after(raw,goal,t):
    channel="missed" if goal==1 else "damaged"
    return next((s["at"]["t"] for s in raw["trace"][t+1:] if s[channel]),None)
