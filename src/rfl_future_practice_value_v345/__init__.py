"""Consequence-based active practice: forecast the effect of one real experience on other decisions."""
import numpy as np
import torch

def target(z,y):
    return np.array([-1.,-1.]) if z&~y else np.array([bool(y&~z&g) for g in (1,2)],float)
TARGET=np.array([[target(z,y) for y in range(4)] for z in range(4)])
def decode(code):
    return (None,0) if code==0 else ((int(code)-1)//2,1<<((int(code)-1)%2))
def code(b,g):return 0 if b is None else 1+2*int(b)+int(g==2)
def legal_options(k,b1):return [b for b in range(4) if b not in (k,b1)]
class Basis:
    def __init__(self,prior,X,ncomp):
        self.prior=prior
        H=self.latent(X);self.mean=H.mean(0);v,d=np.linalg.eigh(np.cov(H.T))
        ix=np.argsort(v)[::-1][:ncomp];self.proj=d[:,ix]/np.sqrt(v[ix]+.02*v.max())
    def latent(self,X):
        with torch.no_grad():h=self.prior.net[:4](torch.from_numpy(X)).numpy()
        return np.column_stack((X,h)).astype('float64')
    def encode(self,X):
        H=(self.latent(X)-self.mean)@self.proj;return np.column_stack((np.ones(len(X)),H)),self.prior.table(X)[1].astype('float64')

def menu(pred,k):
    n=len(k);v=np.column_stack((np.zeros(n),pred.reshape(n,8)))
    v[np.arange(n),1+2*k]=-np.inf;v[np.arange(n),2+2*k]=-np.inf
    return v
class Student:
    def __init__(self,n,lam):
        self.P=np.repeat(np.eye(n)[None]/lam,4,axis=0);self.beta=np.zeros((4,n,2))
    def copy(self):
        other=object.__new__(Student);other.P=self.P.copy();other.beta=self.beta.copy();return other
    def fit_memory(self,f,q,k,z,y,lam):
        for b in range(4):
            ix=k!=b;x=f[ix];self.P[b]=np.linalg.inv(lam*np.eye(f.shape[1])+x.T@x)
            self.beta[b]=self.P[b]@(x.T@(TARGET[z[ix],y[ix,b]]-q[ix,b,:]))
    def update(self,x,q,b,z,y,w):
        v=self.P[b]@x;c=w/(1+w*(x@v))
        err=TARGET[z,y]-(q[b]+x@self.beta[b]);self.beta[b]+=c*v[:,None]*err
        self.P[b]-=c*np.outer(v,v)
    def scores(self,phi,prior):return prior+np.einsum('nd,bdg->nbg',phi,self.beta,optimize=False)
    def decide(self,phi,prior,k):return menu(self.scores(phi,prior),k).argmax(1)

class Library:
    """All consequences purchased on independent historical cases; rows are never next-trial labels."""
    def __init__(self,f,q,k,z,y):
        self.f,self.q,self.k=f,q,k;self.u=np.zeros((len(k),9),np.int8)
        for b in range(4):
            ix=k!=b;self.u[ix,1+2*b:3+2*b]=TARGET[z[ix],y[ix,b]]
    def projection(self,learner,x,q):
        return Forecast(self,learner,x,q)

class Forecast:
    def __init__(self,library,student,x,q):
        self.lib=library;self.st=student;self.x=x;self.q=q
        self.full=menu(student.scores(library.f,library.q),library.k)
        self.before=self.full.argmax(1);self.idx=np.arange(len(self.before))
        self.base=library.u[self.idx,self.before]
    def effects(self,b,z,weights):
        """For each w and actual y: exact total utility change and total switches on the whole library."""
        L=self.lib;st=self.st;x=self.x;v=st.P[b]@x;share=L.f@v;own=x@v
        err=TARGET[z]-(self.q[b]+x@st.beta[b]);j=1+2*b
        other=self.full.copy();other[:,j:j+2]=-np.inf;other_code=other.argmax(1);other_val=other[self.idx,other_code]
        root=self.full[:,j:j+2]  # illegal cells stay -inf
        out={}
        for w in weights:
            delta=share*(w/(1+w*own))
            updated=root[None,:,:]+delta[None,:,None]*err[:,None,:]
            sel=updated[:,:,1]>updated[:,:,0];fav=j+sel.astype(int);win=np.maximum(updated[:,:,0],updated[:,:,1])
            use=(win>other_val)|((win==other_val)&(fav<other_code));after=np.where(use,fav,other_code)
            util=(L.u[self.idx,after]-self.base).sum(axis=1)
            switch=(after!=self.before).sum(axis=1)
            out[w]=np.stack((util,switch),axis=1)
        return out

def revelation(L,st,x,q,rr,z,py,mode):
    wts=(1.,) if mode=='unit' else (2./3.,2.)
    r=L.projection(st,x,q)
    return {b:{w:(py[b]@a).tolist() for w,a in r.effects(b,z,wts).items()} for b in rr}

def priority(value,rr,index,favorite,unit=False):
    b,d=rr
    if unit: pair=[value[j][1.][index] for j in rr]
    else: pair=[.75*value[b][2./3.][index]+.25*value[d][2.][index],.75*value[d][2./3.][index]+.25*value[b][2.][index]]
    return (rr[0] if pair[0]>pair[1] else rr[1] if pair[1]>pair[0] else favorite),pair
