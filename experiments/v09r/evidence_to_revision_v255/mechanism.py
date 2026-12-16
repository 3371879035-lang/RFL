"""The learner: no simulator, latent labels, evaluation table, world type, or scalar total."""
from dataclasses import dataclass,astuple
from itertools import combinations,product
from pathlib import Path
import sys
import numpy as np,torch
from torch import nn
HERE=Path(__file__).resolve().parent
V250=HERE.parent/"factor_trial_v250";sys.path.insert(0,str(V250))
from program import FactorNet,BITS
FULL,PLAN,EXEC=0,1,2
@dataclass(frozen=True)
class Fact:
    event:int; x:int; scope:int; goal:int; out:int; cp:int; ce:int
    def row(self):return astuple(self)
    @property
    def failed(self):return self.out!=self.goal
    def residual(self):
        return (self.out-self.goal-(self.cp if self.scope!=EXEC else 0)-(self.ce if self.scope!=PLAN else 0))%5

class RuleNet(nn.Module):
    """Frozen public-context activations, not answers about the plant."""
    def __init__(self):
        super().__init__();self.encoder=FactorNet()
        self.encoder.load_state_dict(torch.load(V250/"run1/model.pt",weights_only=True,map_location="cpu"))
        self.register_buffer("symbols",torch.arange(1,5,dtype=torch.int64));self.requires_grad_(False);self.eval()
    def forward(self,public_bits):
        v=self.encoder(public_bits);one=torch.ones_like(v[:,:1])
        pairs=v[:,5:];singles=torch.stack((1-v[:,1:5],v[:,1:5]),dim=-1).flatten(1)
        feat=torch.cat((one,singles,pairs),1).to(torch.int64)
        return torch.cat((torch.zeros_like(feat[:,:1]),(feat[:,:,None]*self.symbols).flatten(1)),1)
class Language:
    def __init__(self):
        self.net=RuleNet();self.tab=self.net(torch.from_numpy(BITS).double()).numpy().astype(np.int8)
        self.shape=[()]+[((i,k),) for i in range(4) for k in range(2)]+[((i,k),(j,l)) for i,j in combinations(range(4),2) for k,l in product((0,1),repeat=2)]
        self.size=self.tab.shape[1]
        self.left,self.right=np.unravel_index(np.arange(self.size**2),(self.size,self.size))
        self.hands=(self.tab[:,self.left]+self.tab[:,self.right])%5
        c=np.array([0]+[len(s)+1 for s in self.shape for k in range(4)],dtype=np.int8)
        self.cost=c[self.left]+c[self.right];self.all=np.arange(self.size**2)
    def describe(self,h):
        return None if h==0 else dict(when=list(self.shape[(h-1)//4]),bias=1+(h-1)%4,write=-(1+(h-1)%4)%5)
    def values(self,x,scope,ids):
        if scope==FULL:return self.hands[x,ids]
        return self.tab[x,(self.left if scope==PLAN else self.right)[ids]]
    def commands(self,prog,x):
        return int(-int(self.tab[x,prog[0]])%5),int(-int(self.tab[x,prog[1]])%5)
class FeedbackLearner:
    def __init__(self,lang,support):
        self.lang=lang;self.support=tuple(map(int,support));self.prog=(0,0)
        self.facts=[];self.by_id={};self.handoff={}
    def observe(self,event):
        self.facts.append(event);self.by_id[event.event]=event
    def note_audit(self,event_id,mid):self.handoff[event_id]=int(mid)
    def fit(self):
        l=self.lang;ids=l.all;lo=len(self.facts)
        seen=set()
        for t in range(len(self.facts)-1,-1,-1):
            f=self.facts[t];mid=self.handoff.get(f.event)
            checks=[(f.x,f.scope,f.residual())]
            if mid is not None:checks.append((f.x,PLAN,(mid-f.goal-f.cp)%5))
            trial=ids
            for x,s,z in checks:
                if (x,s,z) not in seen:trial=trial[l.values(x,s,trial)==z]
                if not len(trial):break
            if not len(trial):break
            ids=trial;lo=t;seen.update(checks)
        return ids,lo
    def select_evidence(self,strategy,normal,xrand):
        if strategy=="ordinary":return ("job",int(normal),None)
        ids,lo=self.fit();l=self.lang;n=len(ids)
        if n==1:return ("job",int(normal),0)
        choices=[("job",x,x,FULL) for x in self.support]
        # One eligible past full-job receipt per public context is enough for competing
        # stationary hypotheses. Its actual event time (not retrieval time) stays intact.
        visited=set()
        for f in reversed(self.facts[lo:]):
            if f.scope==FULL and f.event not in self.handoff and f.x not in visited:
                choices.append(("read",f.event,f.x,PLAN));visited.add(f.x)
        scores=[]
        for kind,key,x,s in choices:
            v=l.values(x,s,ids);c=np.bincount(v,minlength=5);scores.append(n*n-int(c@c))
        mx=max(scores)
        if not mx:return ("job",int(normal),0)
        pick=[i for i,v in enumerate(scores) if (v>0 if strategy=="random_info" else v==mx)]
        i=pick[int(xrand*len(pick))];kind,key,_,_=choices[i]
        return kind,key,int(scores[i])
    def nominate(self,u):
        ids,lo=self.fit();l=self.lang;c=l.cost[ids];short=ids[c==c.min()]
        h=int(short[int(u*len(short))])
        return (int(l.left[h]),int(l.right[h])),dict(compatible=len(ids),shortest=len(short),oldest=lo,evidence=len(self.facts)-lo)
    def write_from_trial(self,cand,paired,blind=False):
        prev=self.prog;new=list(prev);verdict=[]
        for j,s in enumerate((PLAN,EXEC)):
            if cand[j]==prev[j]:verdict.append("unchanged");continue
            affected=[(a,b) for a,b in paired if a.scope==s and self.lang.tab[a.x,cand[j]]!=self.lang.tab[a.x,prev[j]]]
            restored=any(a.failed and not b.failed for a,b in affected)
            contradicted=any(b.failed for a,b in affected)
            reason="supported" if restored and not contradicted else "contradicted" if contradicted else "no_positive_test"
            if blind or reason=="supported":new[j]=cand[j]
            verdict.append(reason)
        self.prog=tuple(new)
        return dict(before=prev,candidate=cand,after=self.prog,trial_verdict=verdict)
