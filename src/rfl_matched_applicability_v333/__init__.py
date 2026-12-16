"""A conditional readout trained only on completed, paired interventions."""
from dataclasses import dataclass
import numpy as np
import torch
from rfl_feedback_training_v331 import tensor

def design(actions, old, latent, contextual):
    ranks=np.eye(2); acts=np.eye(4)[list(actions)]
    small=np.column_stack((ranks,ranks*np.asarray(old)[:,None],acts))
    if not contextual:return small
    z=np.asarray(latent)
    return np.column_stack((small,np.tile(z,(2,1)),(acts[:,:,None]*z[None,None,:]).reshape(2,-1)))

@dataclass
class Menu:
    actions: tuple
    old: np.ndarray
    latent: np.ndarray
    x: tuple

class Proposals:
    """Rank alternatives using only the frozen, already experienced network."""
    def __init__(self,prior):
        self.prior=prior
        self.cache={}
    def __call__(self,f,h):
        u=self.prior.features(f,h)
        if id(u) not in self.cache:
            scores={a:self.prior.view(f,h,a)[0] for a in range(4) if a!=f.now.action}
            acts=tuple(sorted(scores,key=lambda a:(-scores[a],a))[:2])
            b=np.array([scores[a] for a in acts],dtype=np.float64)
            with torch.no_grad():
                x,n,old,_=tensor([u]);net=self.prior.net
                outputs,_=net.gru(x)
                z=net.merge(torch.cat((outputs[0,n[0]-1],old[0]),0)).numpy().astype(np.float64)
            norm=np.linalg.norm(z)
            if norm:z=z/norm
            self.cache[id(u)]=Menu(acts,b,z,tuple(design(acts,b,z,k) for k in (False,True)))
        return self.cache[id(u)]

def choose(scores):
    i=int(np.argmax(scores))
    return i+1 if scores[i]>1.e-12 else 0

class Reader:
    def __init__(self,proposals,context):
        self.proposals,self.context=proposals,context
        n=8+5*proposals.prior.net.gru.hidden_size*int(context)
        self.w=np.zeros(n); self.P=np.eye(n)/2.;self.roots=0;self.answers=0
    def scores(self,menu):
        return np.clip(menu.old+menu.x[self.context]@self.w,-1.,1.)
    def decide(self,f,h,mode=None):
        u=self.proposals(f,h);s=self.scores(u);i=choose(s)
        return (u.actions[i-1] if i else None),dict(menu=u.actions,scores=s.tolist(),choice=i)
    def learn(self,menu,indices,labels):
        # Exact ridge online; shared anchor is one unit of evidence per root.
        X=menu.x[self.context]
        for j,d in zip(indices,labels,strict=True):
            x=X[j];px=self.P@x
            denom=len(indices)+float(x@px)
            self.w+=px*((d-menu.old[j]-x@self.w)/denom)
            self.P-=np.outer(px,px)/denom
        self.roots+=1;self.answers+=len(indices)
