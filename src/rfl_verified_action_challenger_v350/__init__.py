"""Challengers learn from verified equality and differences in actual execution."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rfl_scoped_contrast_feedback_v347 import U,dist,soft,logs

VALUES=np.array([-1.,0.,1.])
IDENTITY=np.eye(3)[np.repeat(np.arange(3),3)]

def relation(a,b,t):
    """Same action now is not the same as the same execution."""
    p0=tuple(x[2] for x in a);p1=tuple(x[2] for x in b)
    return 0 if p0==p1 else 2 if p0[t]!=p1[t] else 1

def ranked(model,x,h,p0,k,g):
    p,r,d=model.tables(x,h,p0);joint=p[:,None,:,None]*dist(r,d)
    probs=np.stack([np.einsum('nbzy,zyg->nbg',joint,U==v) for v in (1,-1,0)],axis=-1)
    ii=np.arange(len(k));pr=probs[ii,:,g-1];v=pr[...,0]-pr[...,1];v[ii,k]=-np.inf
    b=v.argmax(1);adv=v[ii,b].copy();v[ii,b]=-np.inf
    return b,adv,pr[ii,b],v.argmax(1)

def prep(x,h,t,g,b,p):
    f=np.column_stack((x,h,t,g==1,g==2,np.eye(4)[b],p)).astype('f')
    lp=np.repeat(logs(p[:,[1,2,0]]),3,axis=1).astype('f')
    return f,lp

def tables(h,lp):
    a=soft(h[:,:9]+lp)
    c=soft(h[:,9:117].reshape(-1,4,9,3))
    d=soft(h[:,117:].reshape(-1,4,9,2,3))
    y=c[...,0,None]*IDENTITY+c[...,1,None]*d[...,0,:]+c[...,2,None]*d[...,1,:]
    return a,c,y

def forecast(a,c,y,k,b):
    fy=y[...,2].copy();fy[...,6:]=0.
    a0=a@np.repeat(VALUES,3);u=np.einsum('nz,nbzy,y->nb',a,y,VALUES);v=np.einsum('nz,nbz->nb',a,fy)
    ii=np.arange(len(b));v[ii,k]=-np.inf;v[ii,b]=-np.inf
    q=v.argmax(1)
    return a0,u,q,fy

def take(primary,alt,u,uq):
    ix=np.arange(len(primary))
    opts=np.column_stack((np.full(len(primary),-1),primary,alt))
    sel=np.column_stack((np.zeros(len(primary)),u,uq)).argmax(1)
    return opts[ix,sel]

class Challenger:
    def __init__(self,seed,lr):
        torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(100,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,333))
        with torch.no_grad():self.net[-1].weight.zero_();self.net[-1].bias.zero_()
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001)
        self.rng=np.random.default_rng(seed+145);self.data=[]
    def add(self,x,lp,a,b,c,y,w):
        self.data.append((x,lp,np.array(a,dtype=int),b,c,y,w.astype('f')))
    def fit(self,n,batch):
        f,lp,a,cand,path,out,w=[torch.from_numpy(np.concatenate(q)) for q in zip(*self.data)]
        N=len(a);k=len(self.data[-1][0]);loss=0.;ii=torch.arange(batch)[:,None]
        for _ in range(n):
            j=self.rng.integers(N,size=batch);j[batch//2:]=self.rng.integers(N-k,N,size=batch-batch//2)
            h=self.net(f[j]);s=a[j];p=path[j].clamp_min(0);q=cand[j].clamp_min(0)
            anchor=F.cross_entropy(h[:,:9]+lp[j],s)
            lbs=F.cross_entropy(h[:,9:117].reshape(batch,4,9,3)[ii,q,s[:,None]].reshape(-1,3),p.reshape(-1),reduction='none').reshape_as(p)
            ds=F.cross_entropy(h[:,117:].reshape(batch,4,9,2,3)[ii,q,s[:,None],(p-1).clamp_min(0)].reshape(-1,3),out[j].clamp_min(0).reshape(-1),reduction='none').reshape_as(p)
            wj=w[j];wa=wj*(p!=0)
            l=anchor+(lbs*wj).sum()/wj.sum().clamp_min(1.)+(ds*wa).sum()/wa.sum().clamp_min(1.)
            self.opt.zero_grad(set_to_none=True);l.backward();self.opt.step();loss+=float(l.detach())
        return loss/n
    def table(self,x,lp):
        with torch.no_grad():h=self.net(torch.from_numpy(x)).numpy()
        return tables(h,lp)
