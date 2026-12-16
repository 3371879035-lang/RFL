"""One-step sensing versus immediate action, trained on paired actual outcomes."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rfl_scoped_contrast_feedback_v347 import U,dist,soft,logs

ID_DIAG=np.eye(3,dtype=bool)
IDX=np.full((3,3),0,dtype=int);IDX[~ID_DIAG]=np.arange(6)
ROWS,COLS=np.nonzero(~ID_DIAG)
GREATER=COLS>ROWS
VALUES=np.array([-1.,0.,1.])

def features(op,ko,now,k):
    eye=np.eye(4,dtype='f')
    return np.r_[np.tanh(np.array(op[1:8],dtype='f')/4.),eye[ko],eye[k],
        np.tanh(np.array(now[1:8],dtype='f')/4.),eye[now[8]],np.zeros(16,dtype='f')].astype('f')

def select_goal(p0):
    p=soft(p0)
    return np.where(p[:,0]+p[:,2]>=p[:,0]+p[:,1],1,2)

def nominate(model,raw,h,p0,k,g):
    p,f,d=model.tables(raw,h,p0);joint=p[:,None,:,None]*dist(f,d)
    prob=np.stack([np.einsum('nbzy,zyg->nbg',joint,U==val) for val in (1,-1,0)],axis=-1)
    ix=np.arange(len(k));chosen=prob[ix,:,g-1];adv=chosen[...,0]-chosen[...,1];adv[ix,k]=-np.inf
    b=adv.argmax(1)
    return b,chosen[ix,b],adv[ix,b]

def timer_x(raw,h,g,b,q):
    return np.column_stack((raw[:,:11],h,g==1,g==2,np.eye(4)[b],q)).astype('f')

def joint(l):
    chance=1/(1+np.exp(-l[:,4]));diag=soft(l[:,5:8]);off=soft(l[:,8:])
    out=np.zeros((len(l),3,3),dtype=l.dtype)
    out[:,ID_DIAG]=(1-chance[:,None])*diag;out[:,~ID_DIAG]=chance[:,None]*off
    greater=off[:,GREATER].sum(1);less=off[:,~GREATER].sum(1)
    ambiguity=-chance*(greater*logs(greater)+less*logs(less))
    return out,ambiguity

def decisions(p):
    n=p.sum(2)@VALUES;w=p.sum(1)@VALUES
    return np.column_stack((np.zeros(len(n)),n,w)).argmax(1)

class Timer:
    def __init__(self,seed,lr):
        torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(68,64),nn.Tanh(),nn.Linear(64,48),nn.Tanh(),nn.Linear(48,14))
        with torch.no_grad():self.net[-1].weight.zero_();self.net[-1].bias.zero_()
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001)
        self.rng=np.random.default_rng(seed+921);self.data=[]
    def add(self,x,p0,z,pair,w):
        self.data.append((x,p0,np.array(z,dtype=int),pair,w.astype('f')))
    def fit(self,steps,batch):
        features,p0,z,t,w=[torch.from_numpy(np.concatenate(q)) for q in zip(*self.data)]
        rem=len(self.data[-1][0]);L=len(z);idx=torch.from_numpy(IDX);tot=0.
        for _ in range(steps):
            j=self.rng.integers(L,size=batch);j[batch//2:]=self.rng.integers(L-rem,L,size=batch-batch//2)
            h=self.net(features[j]);a,b=t[j].clamp_min(0).T
            weight=w[j];diff=a!=b;d1=weight*diff;d0=weight*~diff
            base=F.cross_entropy(h[:,:4]+p0[j],z[j])
            freq=(F.binary_cross_entropy_with_logits(h[:,4],diff.float(),reduction='none')*weight).sum()/weight.sum().clamp_min(1.)
            same=(F.cross_entropy(h[:,5:8],a,reduction='none')*d0).sum()/d0.sum().clamp_min(1.)
            changed=(F.cross_entropy(h[:,8:],idx[a,b],reduction='none')*d1).sum()/d1.sum().clamp_min(1.)
            loss=base+freq+same+changed
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();tot+=float(loss.detach())
        return tot/steps
    def guess(self,x):
        with torch.no_grad():l=self.net(torch.from_numpy(x)).numpy()
        p,v=joint(l)
        return decisions(p),v,p
