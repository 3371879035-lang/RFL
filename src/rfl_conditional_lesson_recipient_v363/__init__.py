"""An evidence was true at its source; learned conditional reach at a new receiver."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
V=np.array([-1.,0.,1.])
def prob(a):
    z=np.exp(a-a.max(axis=1,keepdims=True));return z/z.sum(axis=1,keepdims=True)
def context(desc,orig):
    # Same task-visible coordinates at the two ends, no arena parameters, root, truth or hidden source.
    return np.column_stack((desc[:,:36],2*np.asarray(orig,dtype='f')-1)).astype('f')
def evidence(y,base,posterior):
    return np.column_stack((np.eye(3)[np.asarray(y,int)+1],prob(base),posterior)).astype('f')
def history(h,l,x,y,W,ridge):
    p=prob(l+h@W);coef=(y-p@V)/ridge
    return dict(h=h,l=l,x=x,y=y,W=W,e=evidence(y,l,p),coef=coef)
def decomp(H,hr):
    return (hr@H['h'].T)*H['coef'][None,:]
def rotate(y):
    order=np.arange(len(y))
    for v in (-1,0,1):
        ix=np.flatnonzero(y==v);order[ix]=np.roll(ix,1)
    return order
def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
class ScopeGate(nn.Module):
    def __init__(self,hidden=64,embed=24):
        super().__init__();self.embed=embed
        self.query=nn.Sequential(nn.Linear(38,hidden),nn.SiLU(),nn.Linear(hidden,embed))
        self.ticket=nn.Sequential(nn.Linear(46,hidden),nn.SiLU(),nn.Linear(hidden,2*(embed+1)))
        nn.init.zeros_(self.ticket[-1].weight);nn.init.zeros_(self.ticket[-1].bias)
    def forward(self,xr,xd,e,m,delta,mode,paired=False):
        r=torch.zeros_like(xr) if mode=='D' else xr
        a=torch.zeros_like(xd) if mode=='C' else xd
        q=self.query(torch.cat((r,torch.tanh(m.reshape(-1,1)/3)),1))
        q=torch.cat((q,torch.ones_like(q[:,:1])),1)
        z0,z1=self.ticket(torch.cat((a,e),1)).chunk(2,dim=1)
        def both(z):return (q*z).sum(1) if paired else q@z.T
        return (both(z0)+both(z1)*torch.tanh(delta))/(self.embed+1)**.5
def joint(net,view,xr,xd,e,m0,mg,delta):
    logits=net(xr,xd,e,m0,delta,view)
    return mg+((2*torch.sigmoid(logits)-1)*delta).sum(1)
@torch.no_grad()
def predict(nets,H,hr,m0,xr,shuffle=True):
    mg=m0+hr@(H['W']@V);delta=decomp(H,hr);vr=abs((mg-m0)-delta.sum(1))
    if len(vr) and np.max(vr)>2e-4:raise ArithmeticError(('representer identity',float(vr.max())))
    out={'G':mg};xr=tensor(xr);m=tensor(m0);d=tensor(delta);e=tensor(H['e']);order=rotate(H['y'])
    for view,net in nets.items():
        for k in ([view,'S'] if view=='J' and shuffle else [view]):
            xd=tensor(H['x'][order] if k=='S' else H['x'])
            s=net(xr,xd,e,m,d,view)
            adj=((2*torch.sigmoid(s)-1)*d).sum(1).numpy().astype('d')
            out[k]=mg+adj
    return out, (float(vr.max()) if len(vr) else 0.)
