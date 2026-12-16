"""Learning to investigate a shared decision; diagnosis and adoption have different targets."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize
from scipy.special import logsumexp
TICKETS=('U','M','P','L')
ORDER=('Z','O',*TICKETS)
D=79
H=32
def design(d,pre,full):
    sign=1.-2.*(pre>0.)
    return np.column_stack((d,full,full-pre,sign,d*sign[:,None])).astype('f')
def label(action,u):
    return (1-2*np.asarray(action,dtype=int))*np.asarray(u,dtype=int)
def soft(a):
    return np.exp(a-logsumexp(a,axis=1,keepdims=True))
class Prior(nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.encode=nn.Sequential(nn.Linear(D,48),nn.SiLU(),nn.Linear(48,H),nn.Tanh())
        self.head=nn.Linear(H,3)
    def forward(self,x):return self.head(self.encode(x))
    @torch.no_grad()
    def read(self,x):
        hh=self.encode(torch.from_numpy(x));logits=self.head(hh).numpy().astype('d')
        return np.column_stack([np.ones(len(x)),hh.numpy().astype('d')/np.sqrt(H)]),logits
def historical_fit(x,y,seed,c):
    net=Prior(seed);xx=torch.from_numpy(x);yy=torch.as_tensor(y+1,dtype=torch.long)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    rng=np.random.default_rng(seed);loss=[]
    for epoch in range(c['epochs']):
        perm=rng.permutation(len(y));value=0.
        for j in range(0,len(y),c['batch']):
            ix=perm[j:j+c['batch']]
            l=F.cross_entropy(net(xx[ix]),yy[ix]);opt.zero_grad();l.backward();opt.step()
            value+=float(l.detach())*len(ix)
        loss.append(value/len(y))
    return net.eval(),loss
def adapt(h,base,y,ridge):
    if len(y)==0:return np.zeros((H+1,3),'d'),0.
    classes=np.eye(3)[np.asarray(y,int)+1]
    def obj(v):
        w=v.reshape(H+1,3);a=base+h@w
        vloss=(logsumexp(a,axis=1)-(classes*a).sum(1)).sum()+ridge*(v@v)*.5
        grad=h.T@(soft(a)-classes)+ridge*w
        return vloss,grad.ravel()
    rs=minimize(obj,np.zeros((H+1)*3),method='L-BFGS-B',jac=True,
        options=dict(maxiter=100,gtol=1e-7,ftol=1e-13))
    grad=float(abs(rs.jac).max())
    if not rs.success and grad>2e-5:raise ArithmeticError((rs.message,grad))
    return rs.x.reshape(H+1,3),grad
def groups(co,go,act,ok,perm,n):
    baskets={}
    for j in perm:
        if ok[j]:baskets.setdefault((int(co[j]),int(go[j]),int(act[j])),[]).append(int(j))
    return [v[k:k+n] for v in baskets.values() for k in range(0,len(v),n)]
def purchase(pools,pre,full,static,updated,rng):
    rows=[]
    dist=np.minimum(np.abs(pre),np.abs(full))
    for g in pools:
        rows.append(dict(group=g,U=int(rng.choice(g)),M=min(g,key=dist.__getitem__),
            P=max(g,key=static.__getitem__),L=max(g,key=updated.__getitem__)))
    return rows
def flips(ok,prob):
    return ok & (prob[:,2]>prob[:,0])
def equal_count(co,go,act,ok,perm,wanted,scores):
    out={k:np.zeros(len(act),bool) for k in scores}
    for g in groups(co,go,act,ok,perm,max(1,len(act))):
        n=int(wanted[g].sum())
        for k,v in scores.items():
            js=sorted(g,key=v.__getitem__,reverse=True)
            out[k][js[:n]]=True
    return out
