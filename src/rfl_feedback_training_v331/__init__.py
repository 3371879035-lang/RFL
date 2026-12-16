"""Learn from paid paired outcomes; a text proposal is never a training label."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from random import Random

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from rfl_compound_feedback_v329 import Book as Legacy
from rfl_own_choice_feedback_v328 import ACTIONS, Question

SAME, GAIN, HARM = range(3)
NAMES = ("same","gain","harm")

def kind(new, old):
    return HARM if old & ~new else GAIN if new & ~old else SAME

def relation(new, old):
    return ("trade" if new & ~old else "loss") if old & ~new else "gain" if new != old else "same"

def signed(x):
    return GAIN if x > 1e-12 else HARM if x < -1e-12 else SAME

def seq_input(frame):
    events = {}
    for s in (frame.origin,frame.now):
        prior = tuple(s.past)
        events[s.tick-1] = (prior[:9],int(prior[9]),prior[10:],1.)
        if s.tick not in events:
            events[s.tick] = (s.current,s.action,(0,0,0,0),0.)
    out = np.zeros((4,18),np.float32)
    for i,(_, (x,a,response,known)) in enumerate(sorted(events.items())):
        out[i] = (*np.arcsinh(x)/2,*np.eye(4)[a],*np.arcsinh(response)/2,known)
    return out,len(events)

@dataclass
class Input:
    x: object
    n: int
    old: object
    mask: int

class Features:
    def __init__(self, old):
        self.old,self.cache=old,{}
    def __call__(self,frame,history):
        key=(frame,tuple(history))
        if key not in self.cache:
            x,n=seq_input(frame)
            vs=[0. if b==frame.now.action else self.old.value(Question(frame,b),history,"linked")[0] for b in ACTIONS]
            old=np.array([*self.old.common.reference(frame),*vs],np.float32)
            self.cache[key]=Input(x,n,old,int(frame.now.current[-1]))
        return self.cache[key]

class GRU(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.gru=nn.GRU(18,hidden,batch_first=True)
        self.merge=nn.Sequential(nn.Linear(hidden+8,hidden),nn.Tanh())
        self.ref=nn.Linear(hidden,4)
        self.pair=nn.Linear(hidden,4*4*3)
    def forward(self,x,n,old,mask):
        states,_=self.gru(x)
        h=self.merge(torch.cat([states[torch.arange(len(x)),n-1],old],1))
        z=torch.arange(4)
        possible=((z[None,:] & ~mask[:,None])==0)
        ref=(self.ref(h)+old[:,:4].clamp_min(1.e-7).log()).masked_fill(~possible,-1.e4)
        raw=self.pair(h).view(-1,4,4,3)
        can=torch.stack([torch.ones_like(possible),((mask[:,None]&~z[None,:])!=0),
                         (z[None,:]!=0).expand_as(possible)],-1)
        return ref,raw.masked_fill(~can[:,None,:,:],-1.e4)

def tensor(xs):
    return (torch.from_numpy(np.stack([i.x for i in xs])),
            torch.tensor([i.n for i in xs],dtype=torch.long),
            torch.from_numpy(np.stack([i.old for i in xs])),
            torch.tensor([i.mask for i in xs],dtype=torch.long))

class SeqPolicy:
    def __init__(self,features,net,lr):
        self.features,self.net,self.lr=features,net,lr
        self.cache={}
        self.updates=0
    def snapshot(self):
        p=SeqPolicy(self.features,deepcopy(self.net),self.lr)
        p.updates=self.updates
        return p
    def weights(self):
        import hashlib
        h=hashlib.sha256()
        for v in self.net.state_dict().values():
            h.update(v.detach().numpy().tobytes())
        return h.hexdigest()
    def pred(self,f,his):
        info=self.features(f,his)
        k=id(info)
        if k not in self.cache:
            with torch.no_grad():
                lo,delta=self.net(*tensor([info]))
                p=lo.softmax(-1)[0].numpy()
                q=delta.softmax(-1)[0].numpy()
                self.cache[k]=p,q
        return self.cache[k]
    def view(self,f,his,b,z=None):
        p,q=self.pred(f,his)
        probs=p@q[b] if z is None else q[b,z]
        return float(probs[GAIN]-probs[HARM]),tuple(float(x) for x in probs)
    def decide(self,f,his,mode=None):
        read={b:self.view(f,his,b) for b in ACTIONS if b!=f.now.action}
        b=max(read,key=lambda a:(read[a][0],-a)); v=read[b][0]
        return (b if v>1.e-12 else None),dict(proposal=b,value=v,probs=read[b][1])
    def step(self,loss):
        self.net.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for p in self.net.parameters():
                if p.grad is not None:
                    p.add_(p.grad,alpha=-self.lr)
        self.updates+=1
        self.cache.clear()
    def natural(self,inputs,z):
        if inputs:
            lo,_=self.net(*tensor(inputs))
            self.step(cross_entropy(lo,torch.full((len(inputs),),z,dtype=torch.long)))
    def paid(self,inp,f):
        _,lo=self.net(*tensor([inp]))
        self.step(cross_entropy(lo[:,f.q.action,f.native,:],torch.tensor([kind(f.changed,f.native)])))
    def fit(self,nats,paired,steps,lr,seed):
        # Sample a root uniformly first, then an observation within that root.
        rng=Random(seed); opt=torch.optim.Adam(self.net.parameters(),lr=lr)
        for _ in range(steps):
            a=[rng.choice(rng.choice(nats)) for _ in range(24)]
            b=[rng.choice(rng.choice(paired)) for _ in range(24)]
            lo,q=self.net(*tensor([u[0] for u in (*a,*b)]))
            loss=cross_entropy(lo[:len(a)],torch.tensor([z for _,z in a]))
            loss+=cross_entropy(q[torch.arange(len(a),len(a)+len(b)),
                                  [f.q.action for _,f in b],[f.native for _,f in b]],
                                torch.tensor([kind(f.changed,f.native) for _,f in b]))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        self.net.zero_grad(set_to_none=True)
        self.updates+=steps; self.cache.clear()

class HandPolicy:
    def __init__(self,nom,facts,owns,families,singles):
        self.nom=defaultdict(lambda:[0]*4,{k:list(v) for k,v in nom.items()})
        self.facts=list(facts)
        self.owns,self.families,self.singles=owns,families,singles
        self._book=None
    @property
    def book(self):
        if self._book is None:
            self._book=Legacy(self.nom,self.facts,self.owns,self.families,self.singles)
        return self._book
    def snapshot(self):
        return HandPolicy(self.nom,self.facts,self.owns,self.families,self.singles)
    def view(self,f,his,b,z=None):
        # Literal V329 marginal decision: no invented categorical probabilities.
        v=self.book.value(Question(f,b),his,"linked")[0]
        return float(v),None
    def decide(self,f,his,mode=None):
        return self.book.decide(f,his,"linked")
    def natural(self,points,z):
        for p in points:
            self.nom[p.nominal][z]+=1
        self._book=None
    def paid(self,f):
        self.facts.append(f); self._book=None

