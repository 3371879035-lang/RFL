"""Predictions of paired outcomes from the information actually available at a live decision."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rfl_scoped_contrast_feedback_v347 import OTH,INDEX,WEAVE,U,dist,utility_menu,soft,logs

RAW=42;N_IN=90
def features(op,ko,now,kt,history):
    """Common opening, current public frame, and two observed reaction records."""
    raw=np.r_[np.tanh(np.array(op[1:8],dtype='f')/4),np.eye(4,dtype='f')[ko],np.eye(4,dtype='f')[kt],
              np.tanh(np.array(now[1:8],dtype='f')/4),np.eye(4,dtype='f')[now[8]],
              *[np.r_[np.eye(4,dtype='f')[a],n/3.,np.tanh(dh/4.),broken,missed] for a,n,dh,broken,missed in history]].astype('f')
    assert raw.shape==(RAW,)
    return raw
def embed(prior,raw):
    x=torch.from_numpy(np.ascontiguousarray(raw[:,:11]))
    with torch.no_grad():
        h=prior[:4](x);z=prior[4](h)[:,:4]
    return h.numpy(),z.numpy()
def select_inputs(raw,h,view):
    xx=raw.copy()
    if view=='O':xx[:,15:]=0
    if view=='S':xx[:,26:]=0
    return np.column_stack((xx,h))

class Learner:
    def __init__(self,view,seed,lr):
        self.view=view;torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(N_IN,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,68))
        with torch.no_grad():self.net[-1].weight.zero_();self.net[-1].bias.zero_()
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001)
        self.rng=np.random.default_rng(seed+341);self.data=[]
    def add(self,raw,h,p0,z,y,w):
        self.data.append((select_inputs(raw,h,self.view),p0,np.asarray(z,dtype=int),y,w.astype('f')))
    def fit(self,n,batch):
        x,p0,z,y,w=[torch.from_numpy(np.concatenate(q)) for q in zip(*self.data)];N=len(z);recent=len(self.data[-1][0]);ide=torch.from_numpy(INDEX)
        loss=0.
        for _ in range(n):
            j=self.rng.integers(N,size=batch);j[batch//2:]=self.rng.integers(N-recent,N,size=batch-batch//2)
            hz=self.net(x[j]);zz=z[j];yy=y[j];wt=w[j]
            r=hz[:,4:20].reshape(-1,4,4).gather(-1,zz[:,None,None].expand(-1,4,1)).squeeze(-1)
            dr=hz[:,20:].reshape(-1,4,4,3).gather(-2,zz[:,None,None,None].expand(-1,4,1,3)).squeeze(-2)
            ch=(yy!=zz[:,None])&(yy>=0);dw=wt*ch
            a=F.cross_entropy(hz[:,:4]+p0[j],zz)
            a+=(wt*F.binary_cross_entropy_with_logits(r,ch.float(),reduction='none')).sum()/wt.sum().clamp_min(1)
            ll=dr.log_softmax(-1).gather(-1,ide[zz[:,None],yy.clamp_min(0)][...,None]).squeeze(-1)
            a-=(dw*ll).sum()/dw.sum().clamp_min(1)
            self.opt.zero_grad(set_to_none=True);a.backward();self.opt.step();loss+=float(a.detach())
        return loss/n
    def tables(self,raw,h,p0):
        with torch.no_grad():l=self.net(torch.from_numpy(select_inputs(raw,h,self.view))).numpy()
        pz=soft(l[:,:4]+p0);rh=1/(1+np.exp(-l[:,4:20].reshape(-1,4,4)))
        dd=soft(l[:,20:].reshape(-1,4,4,3))
        return pz,rh,dd
    def choices(self,raw,h,p0,k):
        p,r,d=self.tables(raw,h,p0)
        return utility_menu(p,dist(r,d),k).argmax(1)

def update_book(book,k,z,outs):
    """Count actual opposing experiences, not posterior samples or inferred counterfactual labels."""
    a,b=np.where(outs>=0);y=outs[a,b]
    for g in range(2):
        u=U[z[a],y,g];ok=u!=0
        np.add.at(book,(k[a[ok]],b[ok],z[a[ok]],g,(u[ok]<0).astype(int)),1)
def rank_tests(open_tab,live_tab,book,ij,k,z):
    """Revisit known conflicting questions first, then spend on disagreement about direction."""
    cand=[(j,b) for j in ij for b in range(4) if b!=k];v=[]
    gs=[g for g in range(2) if not z&(1<<g)]
    for j,b in cand:
        a=open_tab[2][j,b,z];h=live_tab[2][j,b,z];pm=(a+h)/2
        info=float(((a*(logs(a)-logs(pm))+h*(logs(h)-logs(pm)))/2).sum())
        f=float((open_tab[1][j,b,z]+live_tab[1][j,b,z])/2)
        seen=book[k,b,z,gs]
        dd=h@U[z,OTH[z]][:,gs];win=int(max(range(len(gs)),key=lambda i:(min(seen[i])>0,dd[i],-gs[i])))
        g=gs[win]
        v.append(dict(conflict=bool(min(seen[win])>0),score=f*info,changes=f,goal=1<<g,
                      open=float(a@U[z,OTH[z],g]),live=float(h@U[z,OTH[z],g]),counts=seen[win].tolist()))
    return cand,v
