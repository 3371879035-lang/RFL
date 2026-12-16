"""Coarsened or exact first-consequence feedback, with identical pre-action networks."""
from math import log
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
H=14;Z=4;MODES=("end","coarse","path")
PAIRS=((1,0),(2,0),(2,1))
def relation(a,b):return int(a!=b and (a&b)==b)-int(a!=b and (a&b)==a)
def first_losses(trace,t,terminal):
    mask=trace[t]["at"]["x"][-1];times=[];why=[]
    for bit,key in ((1,"missed"),(2,"damaged")):
        if not mask&bit:k=-2;cause="already"
        else:
            k=next((j for j,row in enumerate(trace[t:]) if row[key]),-1)
            cause=key if k>=0 else "preserved"
            if k<0 and not terminal&bit:
                assert bit==1 and any(trace[-1]["remaining"]);k=len(trace)-t-1;cause="unfinished"
            assert (k==-1)==bool(terminal&bit)
        times.append(k);why.append(cause)
    return times,why

class Hazard(nn.Module):
    def __init__(self,center,scale):
        super().__init__();self.register_buffer("center",torch.as_tensor(center,dtype=torch.float32))
        self.register_buffer("scale",torch.as_tensor(scale,dtype=torch.float32))
        self.register_buffer("lag",torch.arange(H,dtype=torch.float32))
        self.register_buffer("D",torch.tensor([[relation(a,b) for b in range(4)] for a in range(4)],dtype=torch.float32))
        self.register_buffer("roles",torch.eye(3));self.register_buffer("ids",torch.eye(4))
        self.context=nn.Sequential(nn.Linear(len(center)+8,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh())
        self.mix=nn.Linear(48,Z)
        self.action=nn.Sequential(nn.Linear(48+4+3,48),nn.Tanh(),nn.Linear(48,Z*2*5))
    def forward(self,x,acts):
        # x is the reached prefix, never a later sensor vector or trace length.
        B=len(x);state=self.context(torch.cat((torch.tanh((x-self.center)/self.scale),self.ids[acts[:,:2]].reshape(B,8)),dim=1))
        lp=self.mix(state).log_softmax(-1)
        z=self.action(torch.cat((state[:,None,:].expand(-1,3,-1),self.ids[acts],self.roles.expand(B,-1,-1)),2)).view(B,3,Z,2,5)
        L=H-x[:,0];u=self.lag[None,:]/(L[:,None]-1).clamp(min=1)
        chi=torch.stack((torch.ones_like(u),(self.lag==0).expand_as(u),u,(2*u-1).square(),(self.lag.log1p()/log(H)).expand_as(u)),dim=-1)
        odds=z.flatten(1,3)@chi.transpose(1,2)
        odds=odds.view(B,3,Z,2,H)+torch.log(torch.expm1(log(2)/L))[:,None,None,None,None]
        legal=self.lag[None,:]<L[:,None];legal=legal[:,None,None,None,:]
        no=F.logsigmoid(-odds)*legal
        before=torch.cat((torch.zeros_like(no[...,:1]),torch.cumsum(no[...,:-1],dim=-1)),dim=-1)
        first=(before+F.logsigmoid(odds)).masked_fill(~legal,-1.e25)
        times=torch.cat((first,no.sum(-1,keepdim=True)),dim=-1)
        return lp,times
    def margins(self,x,lp,logtime):
        survive=logtime[...,H].exp()*x[:,None,None,8:10];p,q=survive.unbind(-1)
        mask=torch.stack(((1-p)*(1-q),p*(1-q),(1-p)*q,p*q),dim=-1)
        pi=lp.exp()
        return torch.stack([(((mask[:,a]@self.D)*mask[:,b]).sum(-1)*pi).sum(-1) for a,b in PAIRS],dim=1)
class Policy:
    def __init__(self,net):self.net=net
    def choose(self,x,actions,binary=False):
        with torch.no_grad():
            xx,aa=inputs([dict(x=x,actions=actions)]);pi,tr=self.net(xx,aa)
            d=self.net.margins(xx,pi,tr)[0].tolist()
        o,n,no=d
        if binary:act=int(o>=0)
        else:act=max((1,0,2),key=lambda j:(-o-n,o-no,n+no)[j])
        return act,d

def inputs(records):
    x=torch.from_numpy(np.asarray([r["x"] for r in records],dtype=np.float32))
    acts=torch.tensor([list(r["actions"])+[0]*(3-len(r["actions"])) for r in records],dtype=torch.long)
    return x,acts
def target(q,mode):
    # The end-only reader never consults the 'times' or 'why' fields.
    lo=np.zeros((3,2),np.int64);hi=np.full((3,2),H,np.int64);used=np.zeros((3,2),bool)
    L=H-int(q["x"][0])
    for a,y in enumerate(q["ys"]):
        for g,bit in enumerate((1,2)):
            if not int(q["x"][8+g]):continue
            used[a,g]=True
            if y&bit:lo[a,g]=hi[a,g]=H
            elif mode=="end":hi[a,g]=L-1
            else:
                k=q["times"][a][g];assert 0<=k<L
                if mode=="path" or k==0:lo[a,g]=hi[a,g]=k
                else:lo[a,g]=1;hi[a,g]=L-1
    return lo,hi,used
def data(records,mode):
    x,a=inputs(records);tg=[target(r,mode) for r in records]
    lo,hi,on=[torch.from_numpy(np.stack(t)) for t in zip(*tg)]
    return x,a,lo,hi,on
def joint_nll(pi,time,lo,hi,on):
    t=torch.arange(H+1)
    valid=((t>=lo[:,:,:,None]) & (t<=hi[:,:,:,None]))[:,:,None,:,:]
    part=torch.logsumexp(time.masked_fill(~valid,-1.e25),dim=-1)
    joint=pi+(part*on[:,:,None,:]).sum((1,3))
    return -torch.logsumexp(joint,dim=1)
def step(net,opt,pack):
    x,a,lo,hi,on=pack;opt.zero_grad(set_to_none=True)
    pi,time=net(x,a);l=joint_nll(pi,time,lo,hi,on).mean()
    l.backward();opt.step()
    return float(l.detach())
def subset(dataset,ix):
    return tuple(a[ix] for a in dataset)
def combined(first,second):return tuple(torch.cat((a,b),0) for a,b in zip(first,second))
