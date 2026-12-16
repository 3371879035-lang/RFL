"""Learning a prospective reaction from paid, paired consequences; no timing or goal oracle."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
BITS=(1,2);MASKS=np.arange(4);ALT=np.eye(4,dtype=np.float32);VALUE=np.array([0,1,1,2],np.float32)
GAIN=np.array([[[int(bool((b&~a)&g) and not (a&~b)) for b in range(4)] for a in range(4)] for g in BITS],np.float32)
HARM=np.array([[int(bool(a&~b)) for b in range(4)] for a in range(4)],np.float32)
def utility(z,y,g):return -1 if z&~y else int(bool((y&~z)&g))
def feat(x,a,mu,sd):return np.r_[np.tanh((np.asarray(x)-mu)/sd),ALT[a]].astype('f')
def sha(state):
    h=hashlib.sha256()
    for k,a in sorted(state.items()):h.update(k.encode());h.update(a.tobytes())
    return h.hexdigest()
def soft(v):
    w=np.exp(v-np.max(v,axis=-1,keepdims=True));return w/w.sum(axis=-1,keepdims=True)
class Snapshot:
    def __init__(self,kind,state,mu,sd,name):
        self.kind=kind;self.state=state;self.mu=mu;self.sd=sd;self.name=name;self.cache={}
    def ask(self,x,a):
        key=(tuple(x),a)
        if key not in self.cache:
            v=feat(x,a,self.mu,self.sd);w=self.state
            for j in (0,2):v=np.tanh(w[str(j)+'.weight']@v+w[str(j)+'.bias'])
            v=w['4.weight']@v+w['4.bias'];available=int(x[8])+2*int(x[9]);bad=np.array([bool(y&~available) for y in range(4)])
            if self.kind=='ordinary':
                probs=soft(np.where(bad,-1e9,v.reshape(5,4)));ev=probs@VALUE
                b=max([b for b in range(4) if b!=a],key=lambda b:ev[b]);out=dict(b=b,g=None,adv=float(ev[b]-ev[4]),wait=float(ev[4]),now=float(ev[b]),risk=None,rescue=None,harm=None)
            else:
                native=soft(np.where(bad,-1e9,v[:4]));cp=soft(np.where(bad,-1e9,v[4:68].reshape(4,4,4)))
                joint=native[None,:,None]*cp;gain=(joint[None,:,:,:]*GAIN[:,None,:,:]).sum((2,3))
                harm=(joint*HARM).sum((1,2));tot=gain-harm
                goals=[j for j,g in enumerate(BITS) if g&available]
                gi,b=max(((j,b) for j in goals for b in range(4) if b!=a),key=lambda z:tot[z]);g=BITS[gi]
                vv=float(tot[gi,b]);wait=float(np.tanh(v[68]));risk=float(native[(MASKS&g)==0].sum())
                out=dict(b=b,g=g,adv=vv-max(0.,wait),wait=wait,now=vv,risk=risk,rescue=float(gain[gi,b]),harm=float(harm[b]))
            self.cache[key]=out
        return self.cache[key]
class Learner:
    def __init__(self,kind,mu,sd,seed):
        self.kind=kind;self.mu=mu;self.sd=sd;self.groups=[];self.rng=np.random.default_rng(seed);torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(len(mu)+4,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,69 if kind=='paired' else 20))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0015,weight_decay=.0001)
    def freeze(self,name):return Snapshot(self.kind,{k:v.detach().numpy().copy() for k,v in self.net.state_dict().items()},self.mu,self.sd,name)
    def add(self,group):
        if group:self.groups.append(group)
    def pack(self,x,a,*y):
        return feat(x,a,self.mu,self.sd),int(x[8])+2*int(x[9]),a,*y
    def fit(self,n,start):
        loss=[];N=len(self.groups)
        if N==0:return dict(steps=0,groups=0,loss=None)
        for _ in range(n):
            ix=np.r_[self.rng.integers(N,size=16),self.rng.integers(min(start,N-1),N,size=16)]
            rec=[self.groups[i][int(self.rng.integers(len(self.groups[i])))] for i in ix]
            x,alive,a,*y=zip(*rec);l=self.net(torch.tensor(np.asarray(x)));bad=(torch.arange(4)[None,:]&~torch.tensor(alive)[:,None])!=0;rr=torch.arange(len(x))
            if self.kind=='ordinary':
                ac,final=y;z=l.reshape(-1,5,4)[rr,list(ac)].masked_fill(bad,-1.e9);ll=F.cross_entropy(z,torch.tensor(final))
            else:
                f,Y,wait,valid=y;f=torch.tensor(f);Y=torch.tensor(Y);base=l[:,:4].masked_fill(bad,-1e9)
                al=l[:,4:68].reshape(-1,4,4,4)[rr,:,f,:].masked_fill(bad[:,None,:],-1e9)
                ce=F.cross_entropy(al.flatten(0,1),Y.flatten(),reduction='none').reshape(-1,4)
                differ=(torch.arange(4)[None,:]!=torch.tensor(a)[:,None]);wv=torch.tensor(valid,dtype=torch.float32)
                wl=(torch.tanh(l[:,68])-torch.tensor(wait,dtype=torch.float32))**2
                ll=F.cross_entropy(base,f)+(ce*differ).sum()/differ.sum()+(wl*wv).sum()/wv.sum().clamp(min=1.)
            self.opt.zero_grad(set_to_none=True);ll.backward();self.opt.step();loss.append(float(ll.detach()))
        return dict(steps=n,groups=N,mean_loss=float(np.mean(loss)))
