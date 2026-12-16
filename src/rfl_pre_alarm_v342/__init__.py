"""Pre-alarm consequence learner; both the fallback and a deferred self are practicing policies."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rfl_live_reaction_v340 import feat,soft,GAIN,HARM,VALUE
class Frozen:
    def __init__(self,kind,name,state,mu,sd):
        self.kind,self.name,self.state,self.mu,self.sd=kind,name,state,mu,sd;self.cache={}
    def ask(self,s):
        x,a=s['x'],s['a'];key=(tuple(x),a)
        if key in self.cache:return self.cache[key]
        v=feat(x,a,self.mu,self.sd);w=self.state
        for j in (0,2):v=np.tanh(w[f'{j}.weight']@v+w[f'{j}.bias'])
        h=w['4.weight']@v+w['4.bias'];alive=int(x[8])+2*int(x[9]);bad=(np.arange(4)&~alive)!=0
        z=soft(np.where(bad,-1e9,h[:4]));yy=soft(np.where(bad[None,None,:],-1e9,h[4:].reshape(5,4,4)))
        jt=z[None,:,None]*yy;pg=(jt[None,:,:,:]*GAIN[:,None,:,:]).sum((2,3));ph=(jt*HARM).sum((1,2))
        gs=[j for j in (0,1) if alive&(1<<j)];bs=[b for b in range(4) if b!=a]
        if self.kind!='ordinary':
            u=pg-ph;delta=u[:,:4]-np.maximum(0.,u[:,4,None]);j,b=max(((j,b) for j in gs for b in bs),key=lambda k:delta[k])
            adv=float(delta[j,b]);wait=float(u[j,4])
        else:
            py=jt.sum(1);v=py@VALUE;b=max(bs,key=lambda b:v[b]);wait=float(v[4]);adv=float(v[b]-v[4])
            j=max(gs,key=lambda j:(py[b]-py[4])[(np.arange(4)&(1<<j))!=0].sum())
        q=dict(b=b,g=1<<j,adv=adv,rescue=float(pg[j,b]),harm=float(ph[b]),wait=wait)
        self.cache[key]=q;return q
class Learner:
    def __init__(self,kind,prior,seed):
        self.kind,self.mu,self.sd=kind,prior.mu,prior.sd;self.rng=np.random.default_rng(seed)
        self.net=nn.Sequential(nn.Linear(len(self.mu)+4,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,84))
        with torch.no_grad():
            for n,p in self.net.named_parameters():
                old=torch.from_numpy(prior.state[n])
                if n.startswith('4.'):p.zero_();p[:68].copy_(old[:68])
                else:p.copy_(old)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0015,weight_decay=.0001);self.data=[]
    def freeze(self,key):
        return Frozen(self.kind,key,{k:v.detach().numpy().copy() for k,v in self.net.state_dict().items()},self.mu,self.sd)
    def item(self,s,z,ds,ys):
        x=s['x'];return (feat(x,s['a'],self.mu,self.sd),int(x[8])+2*int(x[9]),z,list(ds),list(ys))
    def add(self,items):
        if items:self.data.append(items)
    def fit(self,first,n):
        N=len(self.data)
        if not N:return dict(n=0,roots=0,added=0,loss=None)
        total=0.;rr=torch.arange(48)
        for _ in range(n):
            ii=np.r_[self.rng.integers(N,size=24),self.rng.integers(min(first,N-1),N,size=24)]
            rows=[self.data[i][self.rng.integers(len(self.data[i]))] for i in ii]
            xx,aa,z,d,y=zip(*rows);h=self.net(torch.tensor(np.asarray(xx)));z=torch.tensor(z);d=torch.tensor(d);y=torch.tensor(y)
            bad=(torch.arange(4)[None,:]&~torch.tensor(aa)[:,None])!=0
            ze=h[:,:4].masked_fill(bad,-1e9);ye=h[:,4:].reshape(-1,5,4,4).masked_fill(bad[:,None,None,:],-1e9)
            if self.kind!='ordinary':
                ce=ye[rr[:,None],d,z[:,None]].reshape(-1,4);loss=F.cross_entropy(ze,z)+F.cross_entropy(ce,y.flatten())
            else:
                # Only a single factual Y is given; no observed Z, no artificial pair.
                ll=F.log_softmax(ze,-1)+F.log_softmax(ye[rr,d[:,0]],-1)[rr,:,y[:,0]]
                loss=-torch.logsumexp(ll,dim=1).mean()
            self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();total+=loss.item()
        return dict(n=n,roots=N,added=N-first,loss=total/n)
