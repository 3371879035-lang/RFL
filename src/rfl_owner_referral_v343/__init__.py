"""Learn proposals from outcomes, and trust in frozen proposals from disjoint, paid trials."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
GOALS=(1,2)
G=np.array([[[bool(g&y&~z) and not bool(z&~y) for y in range(4)] for z in range(4)] for g in GOALS],dtype=np.float32)
H=np.array([[bool(z&~y) for y in range(4)] for z in range(4)],dtype=np.float32)
V=np.array([0.,1.,1.,2.],dtype=np.float32)
def tag(z,y,g):
    return 1 if z&~y else 0 if y&g&~z else 2 # R,H,N

def encode(public):
    xs=np.asarray([q[0][1:8] for q in public],dtype=np.float32)
    aa=np.asarray([q[1] for q in public]);return np.concatenate((np.tanh(xs/4),np.eye(4,dtype=np.float32)[aa]),axis=1)
def soft(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
class Model:
    def __init__(self,seed,ordinary=False):
        torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(11,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,68))
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.002,weight_decay=.0001)
        self.rng=np.random.default_rng(seed+379);self.ordinary=ordinary;self.data=[]
    def table(self,X):
        with torch.no_grad(): h=self.net(torch.from_numpy(X)).numpy()
        z=soft(h[:,:4]);cond=soft(h[:,4:].reshape(-1,4,4,4));j=z[:,None,:,None]*cond
        gain=np.einsum('nbzy,gzy->nbg',j,G);harm=np.einsum('nbzy,zy->nb',j,H)
        h2=np.repeat(harm[:,:,None],2,axis=-1);p=np.stack((gain,h2,np.maximum(0,1-gain-h2)),axis=-1)
        if self.ordinary:
            y=j.sum(2);changes=y-z[:,None,:]
            goal=np.stack([changes[:,:,(1,3)].sum(-1),changes[:,:,(2,3)].sum(-1)],axis=-1)
            u=changes@V
        else:goal=gain-h2;u=goal.max(axis=-1)
        return p,goal,u
    def ask(self,X,k,forced=None):
        p,goal,u=self.table(X);ii=np.arange(len(X));u[ii,k]=-np.inf
        b=u.argmax(1) if forced is None else np.asarray(forced)
        j=goal[ii,b,:].argmax(1)
        return b,1<<j,p[ii,b,j],u[ii,b]
    def observe(self,X,b,z,y):
        self.data.append((X,np.asarray(b,dtype=np.int64),np.asarray(z,dtype=np.int64),np.asarray(y,dtype=np.int64)))
    def fit(self,n):
        X,b,z,y=[torch.from_numpy(np.concatenate(a)) for a in zip(*self.data)];N=len(b);recent=len(self.data[-1][0]);losses=[]
        for _ in range(n):
            idx=self.rng.integers(N,size=96);idx[48:]=self.rng.integers(N-recent,N,size=48)
            h=self.net(X[idx]);zz=z[idx];bb=b[idx];yy=y[idx];ix=torch.arange(len(bb))
            lz=F.log_softmax(h[:,:4],-1);ly=F.log_softmax(h[:,4:].reshape(-1,4,4,4),-1)
            if not self.ordinary:loss=-(lz[ix,zz]+ly[ix,bb,zz,yy]).mean()
            else:
                factual=torch.logsumexp(lz+ly[ix,bb.clamp_min(0),:,yy],dim=1)
                ll=torch.where(bb<0,lz[ix,yy],factual);loss=-ll.mean()
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();losses.append(loss.item())
        return float(np.mean(losses))
    def dump(self):return {k:v.detach().numpy().copy() for k,v in self.net.state_dict().items()}

def vfeat(X,b,g):
    return np.column_stack([X,np.eye(4,dtype=np.float32)[b],(g==1).astype(np.float32),np.ones(len(b),np.float32)]).astype(np.float32)
class Verify:
    def __init__(self,seed):
        self.w=nn.Parameter(torch.zeros(17,3));self.opt=torch.optim.AdamW([self.w],lr=.008,weight_decay=.001)
        self.rng=np.random.default_rng(seed+967);self.data=[]
    def add(self,X,b,g,p,t):
        self.data.append((vfeat(X,b,g),np.log(np.maximum(p,1e-7)),np.asarray(t,dtype=np.int64)))
    def fit(self,n):
        xx,lp,tt=[torch.from_numpy(np.concatenate(x)) for x in zip(*self.data)];losses=[]
        for _ in range(n):
            idx=self.rng.integers(len(tt),size=96)
            loss=F.cross_entropy(lp[idx]+xx[idx]@self.w,tt[idx]);self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();losses.append(loss.item())
        return float(np.mean(losses))
    def predict(self,X,b,g,p):
        return soft(np.log(np.maximum(p,1e-7))+vfeat(X,b,g)@self.w.detach().numpy())

