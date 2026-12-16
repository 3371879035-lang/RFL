"""External task services. Only Fact and explicitly requested real receipts cross into the learner."""
from itertools import combinations
import numpy as np
from mechanism import Fact,FULL,PLAN,EXEC
class Relay:
    def __init__(self,p,e):
        self.p=np.array(p,dtype=int);self.e=np.array(e,dtype=int);self.receipts={};self.events=0;self.ticks=0
    def deliver(self,x,goal,scope,commands):
        cp,ce=commands;mid=goal
        if scope!=EXEC:mid=(goal+int(self.p[x])+cp)%5;self.ticks+=1
        out=mid
        if scope!=PLAN:out=(mid+int(self.e[x])+ce)%5;self.ticks+=1
        f=Fact(self.events,int(x),int(scope),int(goal),int(out),int(cp),int(ce));self.events+=1
        if scope==FULL:self.receipts[f.event]=int(mid)
        return f
    def read(self,event_id):return self.receipts[event_id]
def rule(r,anchor,single=None):
    deg=int(r.integers(1,3)) if single is None else single
    ix=r.choice(4,deg,replace=False);val=int(r.integers(1,5));acts=np.arange(16)
    return val*np.all(((acts[:,None]>>ix)&1)==((anchor>>ix)&1),axis=1).astype(int)
def setup(fi,k):
    fam=("twins","mixed","cancel","transient","outside","healthy")[fi];seed=25528101+fi*10000+k
    public,plant=[np.random.default_rng(z) for z in np.random.SeedSequence([255919,seed]).spawn(2)]
    perm=public.permutation(16).tolist();support=perm[:12];a=support[0];zero=np.zeros(16,dtype=int);d=rule(plant,a)
    sides=[(d,zero)]
    if fam=="twins":sides=[(d,zero),(zero,d)]
    elif fam=="mixed":
        dd=rule(plant,a)
        # Planted identifiable two-object positive control; force a nonzero total at anchor.
        if (dd[a]+d[a])%5==0:dd=np.where(dd!=0,1+(int(dd[a])%4),0)
        sides=[(d,dd)]
    elif fam=="cancel":sides=[(d,(-d)%5)]
    elif fam=="transient":sides=[(d,zero) if k%2==0 else (zero,d)]
    elif fam=="outside":
        bits=plant.choice(4,3,replace=False);active=np.sum(((np.arange(16)[:,None]^a)>>bits)&1,axis=1)%2==0
        o=active*int(plant.integers(1,5));sides=[(o,zero) if k%2==0 else (zero,o)]
    elif fam=="healthy":sides=[(zero,zero)]
    return fam,seed,support,perm[12:],sides
def schedule(seed,index):
    r=np.random.default_rng(np.random.SeedSequence([255022,seed,index]))
    return dict(ut=r.random(6),job=r.integers(12,size=6),goal=r.integers(5,size=6),nom=float(r.random()),panel=r.permutation(12),targets=r.integers(5,size=(3,3)))
