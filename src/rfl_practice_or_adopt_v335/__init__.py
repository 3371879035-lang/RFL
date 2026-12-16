"""A measured triple is one observation. Trying an edit and deploying it have different values."""
import numpy as np
import torch
from rfl_paired_timing_v334 import features,coin

BLOCKS=((0,7),(7,21),(21,31),(31,36))
OPTIONS=("K","W","E")
def signed(y,z):
    return 0 if y==z else -1 if z&~y else 1
triples=np.asarray([(j//16,j//4%4,j%4) for j in range(64)])
S=np.array([[min(signed(int(row[a]),int(row[b])) for b in range(3) if b!=a)
             for a in range(3)] for row in triples],dtype=float)
V=np.array([[0,signed(int(w),int(k)),signed(int(e),int(k))] for k,w,e in triples],dtype=float)
T=np.eye(3)[(np.c_[S,V[:,1:]]+1).astype(int)].reshape(64,15)
def extend(phi,mode,score):
    return np.r_[phi,float(mode=="positive"),float(score)]
def distances(U,X):
    return np.stack([np.square(U[:,None,l:r]-X[None,:,l:r]).mean(axis=2) for l,r in BLOCKS],axis=2)
def pooled_prior(archive,i):
    h=[np.bincount(c,weights=w,minlength=64)/w.sum() for j,(x,c,w,r) in enumerate(archive) if j!=i]
    return np.mean(h,axis=0)
class Geometry:
    def __init__(self,data,prior):
        X,c,w,r=data
        self.center=np.average(X,axis=0,weights=w)
        sd=np.sqrt(np.average((X-self.center)**2,axis=0,weights=w))
        self.std=np.where(sd>1.e-10,sd,1.)
        U=self.norm(X);D=torch.from_numpy(distances(U,U))
        held=torch.from_numpy((r[:,None]!=r[None,:])*w[None,:])
        target=torch.from_numpy(T[c]);p0=torch.from_numpy(prior@T)
        weights=torch.from_numpy(w);self.prior=prior.copy()
        theta=torch.zeros(4,dtype=torch.float64,requires_grad=True)
        opt=torch.optim.LBFGS([theta],max_iter=30,line_search_fn="strong_wolfe",tolerance_change=1.e-10)
        def err():
            gamma=torch.nn.functional.softplus(theta)/np.log(2.)
            h=held/(1+D@gamma).square()
            forecast=(p0+h@target)/(1+h.sum(1,keepdim=True))
            return ((forecast-target).square().sum(1)*weights).sum()/5+0.5*theta.square().sum()
        self.before=float(err().detach())
        def closure():
            opt.zero_grad();l=err();l.backward();return l
        opt.step(closure)
        self.gamma=(torch.nn.functional.softplus(theta).detach().numpy()/np.log(2.)).copy()
        self.after=float(err().detach())
        self.ref=U;self.ref_weights=w/w.sum()
    def norm(self,X):return (X-self.center)/self.std
    def kernel(self,U,X):return (1+distances(U,X)@self.gamma)**-2

class Memory:
    def __init__(self,g,data):
        self.g=g;X,c,w,_=data;self.X=g.norm(X);self.c=c.copy();self.w=w.copy()
        self._counts()
    def _counts(self):
        self.weighted=np.eye(64)[self.c]*self.w[:,None]
        self.refcache=None
    def add(self,observations):
        if observations:
            X,c=zip(*observations);self.X=np.vstack([self.X,self.g.norm(np.array(X))])
            self.c=np.r_[self.c,c];self.w=np.r_[self.w,np.ones(len(c))];self._counts()
    def pred_norm(self,U):
        h=self.g.kernel(U,self.X)
        m=self.g.prior+h@self.weighted;N=1+h@self.w
        return m/N[:,None],N
    def dist(self,x):
        return self.pred_norm(self.g.norm(np.asarray(x))[None,:])[0][0]
    def decision(self,x,value=False):
        p=self.dist(x);m=p@(V if value else S)
        return int(np.argmax(m)),m.tolist(),float(p@(S[:,2]==1)),float(p@(S[:,2]==-1))
    def assess(self,x):
        u=self.g.norm(np.asarray(x))[None,:];p=self.pred_norm(u)[0][0];m=p@S
        if self.refcache is None:
            pp,N=self.pred_norm(self.g.ref);mu=pp@S
            self.refcache=(N,mu,np.argmax(mu,axis=1))
        N,mu,a=self.refcache
        h=self.g.kernel(self.g.ref,u)[:,0];gain=h/(N+h)
        updated=mu[:,None,:]+gain[:,None,None]*(S[None,:,:]-mu[:,None,:])
        improvements=updated.max(2)-updated[np.arange(len(a)),:,a]
        info=float(self.g.ref_weights@(improvements@p))/2
        return dict(dec=int(np.argmax(m)),margin=float(m[2]-max(m[:2])),info=info)
class Decision:
    """A single prospective nomination, with the original fallback retained even if it is a no-op."""
    def __init__(self,prior,mode,seed,timing,role,models):
        self.prior,self.mode,self.seed,self.timing=prior,mode,seed,timing
        self.role,self.models=role,models;self.A=None;self.offer=None;self.frame=None
        self.closed=False;self.pick=None;self.waiting=False
    def decide(self,f,h,mode=None):
        if self.closed:return None,None
        _,b=self.prior.decide(f,h);t=f.now.tick;base=f.now.action
        if self.A is None:self.A=int(b["proposal"])
        old=b["value"]>1.e-12 if self.mode=="positive" else len(h)==int(self.mode[-1])
        if old:
            self.closed=True
            if self.role!="scout" and self.A!=base:
                self.pick=(t,self.A,"old")
                return self.A,None
            return None,None
        if self.waiting or base==self.A:return None,None
        phi=features(f,h,self.A,self.prior.view(f,h,self.A)[1])
        if coin(self.seed,f.now.root,t)>=self.timing.chance(phi):return None,None
        x=extend(phi,self.mode,b["value"]);self.frame=f
        role=self.role
        if role in ("scout","hold","wait","coupled"):
            d={"scout":0,"hold":0,"wait":1,"coupled":2}[role];m=win=harm=None
        else:
            d,m,win,harm=self.models["info" if role=="value" else role].decision(x,role=="value")
        self.offer=dict(t=t,ordinal=len(h),base=base,A=self.A,x=x.tolist(),d=d,m=m,win=win,harm=harm)
        if d==1:self.waiting=True
        else:self.closed=True
        if d==2:self.pick=(t,self.A,"early");return self.A,None
        return None,None
