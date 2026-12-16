"""A conditional preference for actions, learned only from finished paired practices."""
from itertools import combinations
from math import sqrt,exp,erfc,pi
import numpy as np
from rfl_practice_or_adopt_v335 import Memory,Geometry

PAIRS=tuple(combinations(range(4),2))
COMPARE=((1,0),(2,0),(2,1))   # O-K, N-K, N-O
def relation(a,b):
    return int(a!=b and (a&b)==b)-int(a!=b and (a&b)==a)
def sensed(current,past):
    x,p=np.asarray(current,dtype=float),np.asarray(past,dtype=float)
    return np.r_[x[:8],float(int(x[-1])&1!=0),float(int(x[-1])&2!=0),
                 x[1:8]-p[1:8],np.eye(4)[int(p[9])],p[10:]]
def oriented(a,b):
    d=np.zeros(10);d[a]=1.;d[b]=-1.;d[4+PAIRS.index(tuple(sorted((a,b))))]=1. if a>b else -1.
    return d
class Basis:
    def __init__(self,records,weights):
        x=np.stack([q['x'] for q in records])
        self.center=np.average(x,axis=0,weights=weights);s=np.sqrt(np.average((x-self.center)**2,axis=0,weights=weights))
        self.scale=np.where(s>1.e-10,s,1.)
        z=self.z(x);idx=np.linspace(0,len(z)-1,24).astype(int);self.nodes=z[idx]
        distances=((self.nodes[:,None,:]-self.nodes[None,:,:])**2).mean(2)
        self.width=float(np.median(distances[distances>0]))
    def z(self,x):return np.tanh((np.asarray(x)-self.center)/self.scale)
    def h(self,x):
        z=self.z(x);phi=np.exp(-np.square(self.nodes-z).mean(1)/(2*self.width))
        return np.r_[1.,z/sqrt(len(z)),phi/sqrt(len(phi))]
class Contrast:
    def __init__(self,basis,records,wt,context=True):
        self.basis=basis;self.context=context
        design=np.array([self.row(q['x'],q['o'],q['b']) for q in records]);labels=np.array([relation(q['O'],q['K']) for q in records])
        assert design.ndim==2
        self.C=np.linalg.inv(np.eye(design.shape[1])+(design.T*wt)@design)
        self.w=self.C@(design.T@(wt*labels))
        hat=np.sum((design@self.C)*design,axis=1)*wt
        self.noise=float(np.average(((labels-design@self.w)/(1-hat))**2,weights=wt))
        self.purchased=0
    def clone(self):
        obj=object.__new__(type(self));obj.__dict__=self.__dict__.copy();obj.w=self.w.copy();obj.C=self.C.copy();return obj
    def row(self,x,a,b):
        v=oriented(a,b)
        return np.outer(v,self.basis.h(x)).ravel() if self.context else v
    def rows(self,x,acts):
        if self.context:
            rep=self.basis.h(x)
            return np.array([np.outer(oriented(acts[a],acts[b]),rep).ravel() for a,b in COMPARE])
        return np.array([oriented(acts[a],acts[b]) for a,b in COMPARE])
    def choose(self,x,actions,binary=False):
        d=self.rows(x,actions)@self.w
        if binary:winner=(1 if d[0]>=0 else 0)
        else:
            scores=(-d[0]-d[1],d[0]-d[2],d[1]+d[2])
            winner=max((1,0,2),key=lambda a:scores[a])
        return int(winner),d.tolist()
    def value(self,x,acts):
        H=self.rows(x,acts);mu=float(H[0]@self.w);hch=(H@self.C)@H.T;v=hch[:,0]
        s=sqrt(max(0.,self.noise*float(v@np.linalg.solve(3*np.eye(3)+hch,v))))
        if not s:return 0.
        z=abs(mu)/s
        return (s*exp(-.5*z*z)/sqrt(2*pi)-abs(mu)*.5*erfc(z/sqrt(2)))/2
    def add(self,bought):
        if not bought:return
        H=np.vstack([self.rows(q['x'],q['actions']) for q,y in bought]);y=np.array([relation(end[a],end[b]) for q,end in bought for a,b in COMPARE])
        # Woodbury gives the same minimizer as refitting on all completed practices.
        cross=self.C@H.T;step=np.linalg.solve(3*np.eye(len(H))+H@cross,cross.T).T
        self.w+=step@(y-H@self.w);self.C-=step@cross.T;self.purchased+=len(bought)

class StoredScale(Geometry):
    def __init__(self,p):
        self.center,self.std,self.gamma,self.prior=(p[k] for k in ("center","scale","gamma","prior"))

class FrozenEarly(Memory):
    """Rehydrate the existing V335 information-practice readout, without fitting it again."""
    def __init__(self,pack):
        self.g=StoredScale(pack);self.X,self.w,self.c=(pack["info_"+k] for k in ("X","w","c"))
        self._counts()

class Reopen:
    """Only intercept a real old-clock override, at the instant it would be executed."""
    def __init__(self,inner,arm,models):
        self.inner,self.arm,self.models=inner,arm,models;self.site=None;self.frame=None;self.origin=None;self.terminal_window=False
    def decide(self,f,h,mode=None):
        if self.terminal_window:return None,None
        pre=self.inner
        a,belief=pre.decide(f,h,mode)
        if pre.closed:self.terminal_window=True
        if a is None or pre.pick[-1]!="old":return a,belief
        b=f.now.action
        alternatives={j:pre.prior.view(f,h,j)[0] for j in range(4) if j not in (a,b)}
        new=max(alternatives,key=lambda j:(alternatives[j],-j));actions=(b,a,new)
        x=sensed(f.now.current,f.now.past);m=self.arm;sc=None
        fixed={'closed':1,'veto':0,'alt':2,'scout':0}
        if m in fixed:d=fixed[m]
        else:d,sc=self.models["active" if m=="binary" else m].choose(x,actions,m=="binary")
        self.site=dict(t=f.now.tick,ordinal=len(h),early_wait=pre.offer is not None,actions=actions,x=x.tolist(),
                       previous=f.now.past,visible=f.now.current,d=d,scores=sc,alternative_scores=alternatives)
        self.frame=f
        return (actions[d] if d else None),None
