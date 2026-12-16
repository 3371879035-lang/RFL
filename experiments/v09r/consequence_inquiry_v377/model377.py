"""Same probabilistic program, two ways to learn from paired experience."""
import numpy as np
import torch
from torch import nn
from copy import deepcopy

def code(d,z0,z,g):
    dg=int(bool(z&g))-int(bool(z0&g));other=3^int(g)
    do=int(bool(z&other))-int(bool(z0&other));bi=3*(dg+1)+do+1
    if d==0:
        assert z0==z
        return 0
    return 1+(d-1)*9+bi

def difference(a,b):
    for j,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            assert j>=2
            return 1 if j==2 else 2
    assert a==b
    return 0

def consequence(b):
    g,o=b
    return -1 if min(g,o)<0 else int(g>0)

DELTA=np.array([[0,0]]+[[g,o] for _ in (1,2) for g in (-1,0,1) for o in (-1,0,1)],int)
U=np.array([consequence(x) for x in DELTA],int);D=np.r_[0,np.ones(9,int),np.full(9,2,int)]
MASK=torch.as_tensor(np.eye(3)[U+1],dtype=torch.float32)
LUT=np.eye(3)[U+1].astype('f')
def marg(p):return p@LUT
def values(p):
    prob=marg(p);return prob[...,2]-prob[...,0]
def choose(p,nom):
    a=values(p).copy();a[np.arange(len(a)),nom]=-np.inf
    return np.argmax(np.c_[np.zeros(len(a)),a],axis=1)
def query_rank(a,b,nom):
    a=marg(a).clip(1e-12,1);b=marg(b).clip(1e-12,1);m=(a+b)/2
    score=.5*np.sum(a*np.log(a/m)+b*np.log(b/m),axis=-1)
    score[np.arange(len(a)),nom]=-np.inf
    return 1+np.argmax(score,axis=1)
class Head(nn.Module):
    def __init__(self,dim,width):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(dim,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh())
        self.out=nn.Linear(width,4*21)
    def forward(self,x):
        h=self.out(self.hidden(x)).reshape(-1,4,21)
        ld=h[:,:,:3].log_softmax(-1);lb=h[:,:,3:].reshape(-1,4,2,9).log_softmax(-1)
        return torch.cat((ld[:,:,:1],(ld[:,:,1:,None]+lb).flatten(2)),2)
class Fit:
    def __init__(self,seed,cfg,warm,mode):
        torch.manual_seed(seed);self.mode=mode
        x=warm[0];self.center=x.mean(0,dtype=np.float64).astype('f');self.scale=np.maximum(x.std(0,dtype=np.float64),.15).astype('f')
        self.net=Head(x.shape[1],cfg['width']);self.opt=torch.optim.Adam(self.net.parameters(),lr=cfg['lr'])
    def clone(self):return deepcopy(self)
    def tensor(self,x):
        return torch.from_numpy(np.ascontiguousarray((x-self.center)/self.scale,dtype=np.float32))
    def frozen(self):return {k:v.detach().clone() for k,v in self.net.state_dict().items()}
    def proba(self,x,weights=None):
        with torch.no_grad():
            if weights is None:y=self.net(self.tensor(x))
            else:y=torch.func.functional_call(self.net,weights,(self.tensor(x),))
            return y.exp().numpy()
    def fit(self,table,indices):
        xx=self.tensor(table[0]);m=torch.as_tensor(table[1],dtype=torch.long)-1;t=torch.as_tensor(table[2],dtype=torch.long)
        u=torch.as_tensor(U[table[2]]+1,dtype=torch.long);mapping=torch.as_tensor(U+1)
        for sample in indices:
            j=torch.from_numpy(sample);allp=self.net(xx[j]);logp=allp[torch.arange(len(j)),m[j]]
            if self.mode=='joint':loss=-logp[torch.arange(len(j)),t[j]].mean()
            else:loss=-torch.logsumexp(logp.masked_fill(mapping[None,:]!=u[j,None],-torch.inf),dim=-1).mean()
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step()
def merge(one,two):return tuple(np.concatenate((a,b)) for a,b in zip(one,two))
def schedule(rng,n,m,steps,batch):
    """Same old draws and identical batch size; history-only shadow substitutes independent old rows for fresh half."""
    a=rng.integers(n,size=(steps,batch//2));b=rng.integers(m,size=(steps,batch-batch//2))+n
    repl=rng.integers(n,size=b.shape)
    return np.concatenate((a,b),1),np.concatenate((a,repl),1)
