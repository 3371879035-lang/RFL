"""Learn from the consequences of a first hypothesis, not from a teacher's choice."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROUTES=('N','L','K')
def outcome(z,y,g):
    if z&~y:return 3   # actual harm/trade
    if (y&~z)&g:return 2   # safe, named rescue
    return int(not(z&g))   # safe originally / at risk and not rescued
def input_vector(site,mu,sd):
    p=site['p']
    return np.r_[np.tanh((np.asarray(site['x'])-mu)/sd),np.eye(4)[site['a']],np.eye(4)[p['b']],
                 [float(p['g']==1),float(p['g']==2)],[p[k] for k in ('risk','rescue','harm','wait','adv')]].astype('float32')
def soft(z):
    q=np.exp(z-z.max(axis=-1,keepdims=True));return q/q.sum(axis=-1,keepdims=True)
class Frozen:
    def __init__(self,kind,name,state,mu,sd):
        self.kind,self.name,self.state,self.mu,self.sd=kind,name,state,mu,sd
    def ask(self,site):
        w=self.state;h=input_vector(site,self.mu,self.sd)
        for j in (0,2):h=np.tanh(w[f'{j}.weight']@h+w[f'{j}.bias'])
        probs=soft((w['4.weight']@h+w['4.bias']).reshape(3,4))
        if self.kind=='paired':v=np.r_[probs[:2,2]-probs[:2,3],np.float32(0.)]
        else:v=probs@np.array([0,1,1,2],np.float32)
        return dict(route=int(np.argmax(v)),scores=v.tolist(),p=probs.tolist())
class Learner:
    def __init__(self,kind,mu,sd,seed):
        self.kind,self.mu,self.sd=kind,mu,sd;self.rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(len(mu)+15,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,12))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0015,weight_decay=.0001)
        self.x=[];self.y=[]
    def add(self,site,labels):
        self.x.append(input_vector(site,self.mu,self.sd));self.y.append(labels)
    def freeze(self,name):
        return Frozen(self.kind,name,{k:v.detach().numpy().copy() for k,v in self.net.state_dict().items()},self.mu,self.sd)
    def fit(self,first,n):
        X=torch.tensor(np.array(self.x));Y=torch.tensor(self.y);N=len(Y);loss=0.
        for _ in range(n):
            ii=np.r_[self.rng.integers(N,size=24),self.rng.integers(min(first,N-1),N,size=24)]
            y=Y[ii];l=self.net(X[ii]).reshape(-1,3,4)
            if self.kind=='paired':err=F.cross_entropy(l.reshape(-1,4),y.flatten())
            else:err=F.cross_entropy(l[torch.arange(len(ii)),y[:,0]],y[:,1])
            self.opt.zero_grad(set_to_none=True);err.backward();self.opt.step();loss+=err.item()
        return dict(n=n,all=N,new=N-first,mean_loss=loss/n)
