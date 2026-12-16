"""Learn the scope of a correction from real contrastive experience."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OTH=np.array([[y for y in range(4) if y!=z] for z in range(4)])
WEAVE=np.eye(4)[OTH]
INDEX=np.zeros((4,4),int)
for z,ys in enumerate(OTH):INDEX[z,ys]=np.arange(3)
def utility(z,y,g):
    return -1 if int(z)&~int(y) else int(bool(g&int(y)&~int(z)))
U=np.array([[[utility(z,y,g) for g in (1,2)] for y in range(4)] for z in range(4)],float)
def goals(z,y1):return [g for g in (1,2) if not z&g and utility(z,y1,g)!=1]
def option(code):
    return (None,0) if code==0 else ((int(code)-1)//2,1<<((int(code)-1)%2))
def encode(b,g):return 0 if b is None else 1+2*int(b)+int(g==2)
def direction_row(conds,z,gs):
    return conds@U[z,OTH[z]][:,[g-1 for g in gs]]
def soft(h):
    v=np.exp(h-h.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def logs(p):return np.log(np.maximum(p,1e-12))
def dist(r,d):
    ret=r[...,None]*np.einsum('...zj,zjy->...zy',d,WEAVE)
    return ret+(1-r)[...,None]*np.eye(4)
def utility_menu(pz,cond,k):
    v=np.einsum('nz,nbzy,zyg->nbg',pz,cond,U).reshape(len(k),8)
    plan=np.column_stack((np.zeros(len(k)),v))
    plan[np.arange(len(k)),1+2*k]=-np.inf;plan[np.arange(len(k)),2+2*k]=-np.inf
    return plan
def anchor_offsets(net,x):
    with torch.no_grad():
        h=net(torch.from_numpy(x));ly=h[:,4:].reshape(-1,4,4,4)
        others=ly.gather(-1,torch.from_numpy(OTH).view(1,1,4,3).expand(len(x),4,-1,-1))
        rr=torch.logsumexp(others,dim=-1)-ly.diagonal(dim1=-2,dim2=-1)
    return h[:,:4].numpy(),rr.numpy(),others.numpy()
def pairs(counts):
    n=counts.sum(-1);di=counts.diagonal(axis1=-2,axis2=-1);cf=np.take_along_axis(counts,OTH[None,None,:,:],axis=-1)
    return ((n-di)/n),cf/cf.sum(-1,keepdims=True)

class Scope:
    def __init__(self,prior,seed,alpha,lr):
        torch.manual_seed(seed)
        self.prior=prior
        self.net=nn.Sequential(nn.Linear(11,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,68))
        with torch.no_grad():self.net[-1].weight.zero_();self.net[-1].bias.zero_()
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001);self.rng=np.random.default_rng(seed+927)
        self.counts=np.full((4,4,4,4),alpha,float);self.w=np.full((4,4,4,2),.5)
        self.data=[]
    def remember(self,x,k,z,y,w):
        n=len(z)
        kk,bb=np.where(y>=0);z=np.asarray(z,dtype=int)
        np.add.at(self.counts,(k[kk],bb,z[kk],y[kk,bb]),w[kk,bb])
        self.data.append((x,z,y,w.astype('float32'),*anchor_offsets(self.prior,x)))
    def fit(self,steps,batch):
        x,z,y,w,z0,r0,d0=[torch.from_numpy(np.concatenate(q)) for q in zip(*self.data)]
        N=len(z);new=len(self.data[-1][0]);idx=torch.from_numpy(INDEX);loss=0.
        for _ in range(steps):
            j=self.rng.integers(N,size=batch);j[batch//2:]=self.rng.integers(N-new,N,size=batch-batch//2);u=self.net(x[j]);ss=z[j]
            freq=(u[:,4:20].reshape(-1,4,4)+r0[j]).gather(-1,ss[:,None,None].expand(-1,4,1)).squeeze(-1)
            dr=(u[:,20:].reshape(-1,4,4,3)+d0[j]).gather(-2,ss[:,None,None,None].expand(-1,4,1,3)).squeeze(-2)
            yy=y[j].clamp_min(0);wt=w[j];diff=(y[j]!=ss[:,None])&(y[j]>=0);dirwt=wt*diff
            l=F.cross_entropy(u[:,:4]+z0[j],ss)
            l+=(F.binary_cross_entropy_with_logits(freq,diff.float(),reduction='none')*wt).sum()/wt.sum()
            logp=dr.log_softmax(-1).gather(-1,idx[ss[:,None],yy][...,None]).squeeze(-1)
            l-=(logp*dirwt).sum()/dirwt.sum().clamp_min(1)
            self.opt.zero_grad(set_to_none=True);l.backward();self.opt.step();loss+=float(l.detach())
        return loss/steps
    def refresh(self,value):
        self.w[:]=(1-value)*self.w+value/2
    def observe_evidence(self,L):
        self.w[:]=after_weight(self.w,L)
    def tables(self,x,k):
        z0,r0,d0=anchor_offsets(self.prior,x)
        with torch.no_grad():
            h=self.net(torch.from_numpy(x)).numpy()
        pz=soft(h[:,:4]+z0)
        d=soft(h[:,20:].reshape(-1,4,4,3)+d0).astype(float)
        q=h[:,4:20].reshape(-1,4,4)+r0;rr=1/(1+np.exp(-q))
        rbar,dbar=pairs(self.counts)
        return pz,np.stack((rbar[k],rr),axis=-1),np.stack((dbar[k],d),axis=-2)
    def predict(self,x,k,mode='mix'):
        p,r,d=self.tables(x,k)
        if mode=='mix':rho,direction=mix(r,d,self.w[k])
        else:
            j=int(mode=='local');rho,direction=r[...,j],d[...,j,:]
        return utility_menu(p,dist(rho,direction),k).argmax(1)
def mix(r,d,w):
    return r[...,0]+w[...,0]*(r[...,1]-r[...,0]), d[...,0,:]+w[...,1,None]*(d[...,1,:]-d[...,0,:])
def evidence(r,d,z,y):
    if z==y:return np.array([logs(1-r[1])-logs(1-r[0]),0.])
    i=INDEX[z,y];return np.array([logs(r[1])-logs(r[0]),logs(d[1,i])-logs(d[0,i])])
def after_weight(w,e):
    w=np.clip(w,1e-15,1-1e-15)
    x=np.log(w)-np.log1p(-w)+e;a=np.exp(-np.abs(x))
    return np.where(x>=0,1/(1+a),a/(1+a))
def row(e,j,b,z):
    return e[1][j,b,z],e[2][j,b,z]

def seek(tab,weights,js,alts,k,z,goalsets):
    """Return the two scores for each candidate test. Only pre-practice distributions enter."""
    p=[(j,b) for j in js for b in alts];out={x:None for x in p}
    for b in alts:
        r=tab[1][js,b,z];d=tab[2][js,b,z];w=weights[k,b,z];od=np.array([1-w[1],w[1]])
        rho=r[:,0]+w[0]*(r[:,1]-r[:,0]);cf=np.zeros(len(js))
        for i,g in enumerate(goalsets):
            mu=direction_row(d[i],z,g)
            default=max(0.,float((od@mu).max()))
            val=np.einsum('h,rhy,hg->ryg',od,d,mu)
            cf+=rho[i]*(np.maximum(0,val.max(-1)).sum(1)-default)/len(js)
        full=od@d
        info=(d*(logs(d)-logs(full[:,None,:]))*od[None,:,None]).sum((1,2))*rho
        for j,x,y in zip(js,rho*cf,info):
            out[j,b]=(0. if abs(x)<1e-12 else max(0.,float(x)),0. if abs(y)<1e-12 else max(0.,float(y)))
    return out
