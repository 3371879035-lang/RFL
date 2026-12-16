"""A consequence head trained by factual outcomes of BEFORE and AFTER decisions."""
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rfl_future_practice_value_v345 import Forecast,TARGET

def outcome(z,y):
    t=TARGET[z,y]
    return np.where(t>0,0,np.where(t<0,1,2))
def menu_values(p):
    return np.column_stack((np.zeros(len(p)),(p[...,0]-p[...,1]).reshape(len(p),8)))
def plan_prob(p,c):
    return np.array([0.,0.,1.]) if c==0 else p[(c-1)//2,(c-1)%2]
def model(seed):
    torch.manual_seed(seed)
    a=nn.Sequential(nn.Linear(11,32),nn.Tanh(),nn.Linear(32,24))
    with torch.no_grad():a[-1].weight.zero_();a[-1].bias.zero_()
    return a
def predict(net,x,p0):
    with torch.no_grad():
        xp=torch.from_numpy(x)
        return (net(xp).reshape(-1,4,2,3)+torch.from_numpy(np.log(np.maximum(p0,1e-7)))).softmax(-1).numpy()
def values(student,x,q,alts,z,py,panel,wts):
    sim=Forecast(panel,student,x,q)
    return {b:{w:(py[b]@a).tolist() for w,a in sim.effects(b,z,wts).items()} for b in alts}
def panel(f,q,k,forecast):
    return SimpleNamespace(f=f,q=q,k=k,u=menu_values(forecast))
class Credit:
    def __init__(self,seed,lr,pair_weight):
        self.net=model(seed);self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001)
        self.rng=np.random.default_rng(seed+119);self.pair_weight=pair_weight;self.batches=[]
    def record(self,x,p0,labels,old,new,delta):
        self.batches.append(tuple(np.asarray(o,dtype=t) for o,t in zip((x,np.log(np.maximum(p0,1e-7)),labels,old,new,delta),(np.float32,np.float32,np.int64,np.int64,np.int64,np.float32))))
    def learn(self,steps,n):
        x,lp,t,prev,nxt,d=[torch.from_numpy(np.concatenate(a)) for a in zip(*self.batches)]
        nnew=len(self.batches[-1][0]);i=torch.arange(n);losses=[]
        for _ in range(steps):
            j=self.rng.integers(len(x),size=n);j[n//2:]=self.rng.integers(len(x)-nnew,len(x),size=n-n//2)
            logits=self.net(x[j]).reshape(-1,4,2,3)+lp[j];l=logits.log_softmax(-1);t0=t[j];mask=t0>=0
            ce=-(l.gather(-1,t0.clamp_min(0)[...,None]).squeeze(-1)*mask).sum((1,2))/mask.sum((1,2))
            p=l.exp();u=torch.cat((x.new_zeros((n,1)),(p[...,0]-p[...,1]).reshape(n,8)),dim=1);v=prev[j]>=0
            delta=u[i,nxt[j].clamp_min(0)]-u[i,prev[j].clamp_min(0)]
            pair=(delta-d[j]).square()
            loss=ce.mean()+self.pair_weight*(pair*v).sum()/v.sum().clamp_min(1)
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();losses.append(float(loss.detach()))
        return float(np.mean(losses))
