"""Credit-aware question selection on paid, observed trajectories; no-preview deployment."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rfl_owner_referral_v343 import Model,Verify,encode,tag,soft
BITS=(1,2);WIDTH=14;CHAN=9
def targets(z,y1):
    return [g for g in BITS if not z&g and tag(z,y1,g)!=0]
def route(tr0,tr):
    a=tuple(t[2] for t in tr0);b=tuple(t[2] for t in tr)
    return 0 if a==b else 1 if a[0]==b[0] else 2
def observed(tr):
    s=np.zeros((WIDTH,CHAN),np.float32)
    for j,t in enumerate(tr):
        s[j,0]=1.;s[j,1+t[2]]=1.;s[j,5:]=[np.tanh(t[4]/4),np.tanh(t[5]/8),t[6],t[7]]
    return s
def pack(x,b1,z,y1,r0,r1):
    return (np.r_[x,np.eye(4,dtype='f')[b1],np.eye(4,dtype='f')[z],np.eye(4,dtype='f')[y1]].astype('f'),np.column_stack((r0,r1)).astype('f'))
class Reader(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.frame=nn.Linear(19,24);self.weight=nn.Linear(24,1)
        self.head=nn.Sequential(nn.Linear(23+48,64),nn.Tanh(),nn.Linear(64,48),nn.Tanh(),nn.Linear(48,60))
        self.register_buffer('clock',torch.arange(WIDTH,dtype=torch.float32)[None,:,None]/(WIDTH-1))
    def forward(self,X,S):
        if self.kind=='T':c=X.new_zeros((X.shape[0],48))
        else:
            ss=S[:,:1] if self.kind=='I' else S
            time=self.clock[:,:ss.size(1)].expand(len(ss),-1,-1);h=torch.tanh(self.frame(torch.cat((ss,time),-1)))
            mask=(ss[:,:,0]+ss[:,:,CHAN])>0;w=self.weight(h).squeeze(-1).masked_fill(~mask,-1e8).softmax(1)
            c=torch.cat((h[:,0],(w[:,:,None]*h).sum(1)),dim=1)
        return self.head(torch.cat((X,c),dim=1)).view(-1,4,15)
class Seeker:
    def __init__(self,kind,seed):
        torch.manual_seed(seed);self.net=Reader(kind);self.rng=np.random.default_rng(seed+23);self.data=[]
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0018,weight_decay=.0001)
    def add(self,records):
        if records:self.data.append(tuple(np.asarray(v) for v in zip(*records)))
    def fit(self,n):
        x,s,b,m,y=[torch.from_numpy(np.concatenate(v)) for v in zip(*self.data)];recent=len(self.data[-1][0]);losses=[]
        for _ in range(n):
            j=self.rng.integers(len(b),size=96);j[48:]=self.rng.integers(len(b)-recent,len(b),size=48);ii=torch.arange(len(j))
            h=self.net(x[j],s[j])[ii,b[j]];loss=F.cross_entropy(h[:,:3],m[j])+F.cross_entropy(h[:,3:].view(-1,3,4)[ii,m[j]],y[j])
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();losses.append(loss.item())
        return float(np.mean(losses))
    def tables(self,X,S):
        with torch.no_grad():h=self.net(torch.from_numpy(X),torch.from_numpy(S)).numpy()
        mp=soft(h[:,:,:3]);p=(mp[:,:,:,None]*soft(h[:,:,3:].reshape(-1,4,3,4))).sum(2)
        return mp,p
def choice(py,mp,k,b1,z,y1,forced=None):
    allowed=targets(z,y1);assert allowed
    moves=[int(forced)] if forced is not None else [b for b in range(4) if b not in (k,b1)]
    fit=lambda b,g:float(np.sum([py[b,y] for y in range(4) if tag(z,y,g)==0],dtype=np.float64))
    v,b,g=max(((fit(b,g),-b,-g) for b in moves for g in allowed));b=-b;g=-g
    return dict(b=b,g=g,p=v,h=float(sum(py[b,y] for y in range(4) if z&~y)),route=None if mp is None else mp[b].tolist())

class Deploy(Model):
    """Two trials on one root earn two changed-branch labels but only one baseline target."""
    def record(self,X,z,b1,y1,b2,y2):
        self.data.append((X,*[np.asarray(v,dtype=np.int64) for v in (z,b1,y1,b2,y2)]))
    def learn(self,n):
        x,z,b1,y1,b2,y2=[torch.from_numpy(np.concatenate(v)) for v in zip(*self.data)];N=len(z);recent=len(self.data[-1][0]);losses=[]
        for _ in range(n):
            j=self.rng.integers(N,size=96);j[48:]=self.rng.integers(N-recent,N,size=48);ii=torch.arange(96)
            h=self.net(x[j]);lz=h[:,:4].log_softmax(-1);ly=h[:,4:].reshape(-1,4,4,4).log_softmax(-1)
            present=(b2[j]>=0).float();ll1=ly[ii,b1[j],z[j],y1[j]];ll2=ly[ii,b2[j].clamp_min(0),z[j],y2[j].clamp_min(0)]
            loss=-(lz[ii,z[j]]+(ll1+present*ll2)/(1+present)).mean()
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();losses.append(loss.item())
        return float(np.mean(losses))
def read_old_cond(model,x,z):
    with torch.no_grad():h=model.net(torch.from_numpy(x)).numpy()
    return soft(h[:,4:].reshape(-1,4,4,4))[np.arange(len(x)),:,z,:]

