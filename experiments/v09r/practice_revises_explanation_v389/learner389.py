"""Only completed equipment receipts and public states enter predict; observe/fit are separate."""
import numpy as np
from channels388 import bank,BANK_NAMES,pick
NAMES=['early_'+n for n in BANK_NAMES]+['late_'+n for n in BANK_NAMES]+[f'{nm}{j}_{a}' for j in range(3) for nm in ('submitted','executed') for a in range(4)]+[f'redirected{j}' for j in range(3)]
def encode(o,q,e):
    # rows x time x public fields, and the three already-completed commands/receipts
    o=np.asarray(o,int).reshape(-1,4,10);q=np.asarray(q,int).reshape(-1,3);e=np.asarray(e,int).reshape(-1,3)
    h=bank(o[:,0],o[:,1],e[:,0]);c=bank(o[:,2],o[:,3],e[:,2])
    return np.c_[h,c,*[np.eye(4,dtype=int)[v[:,j]] for j in range(3) for v in (q,e)],q!=e].astype(np.int16)
def menu(v,action):return np.where(action>=0,v[np.arange(len(v)),np.maximum(action,0)],0.)
def design(v,base,cand,goal):
    # Both scores on the candidate's scale, pre-action. Context can raise or lower reliance.
    margin=menu(v,cand)-menu(v,base)
    return np.c_[np.ones(len(v)),margin,goal==1,(goal==1)*margin,np.eye(5)[cand+1][:,1:],np.eye(5)[base+1][:,1:],(cand>=0)*margin,(base>=0)*margin]
class Trust:
    def __init__(self,lam):
        self.G=lam*np.eye(14);self.r=np.zeros(14);self.w=self.r.copy();self.n=0
    def observe(self,x,delta):
        self.G+=x.T@x;self.r+=x.T@delta;self.n+=len(x);self.w=np.linalg.solve(self.G,self.r)
    def vote(self,x,cand,inc):return np.where(x@self.w>0,cand,inc)
def matrix(t,columns):
    return np.column_stack([np.ones(len(t)) if f<0 else t[:,f]>c for f,c in columns]).astype(float)
class Sparse:
    def __init__(self,linked,lam,nterm):self.linked=linked;self.lam=lam;self.nterm=nterm;self.co={}
    def fit(self,t0,t1,en0,en1,b0,b1,y0,y1,g,a):
        for goal in (1,2):
            for act in range(4):
                ix=(g==goal)&(a==act);key=f'{goal}:{act}'
                if not ix.any():continue
                L=t0[ix];R=t1[ix];lh=en0[ix,None];rh=en1[ix,None];both=np.vstack((L,R))
                cuts=[(-1,0)]+[(j,int(v)) for j in range(both.shape[1]) for v in np.unique(both[:,j])[:-1]]
                F=matrix(L,cuts)*lh;G=matrix(R,cuts)*rh
                m,d=(.5,1.5) if self.linked else (1.,1.)
                T=np.vstack(((F+G)*(.5*np.sqrt(m)),(G-F)*(.5*np.sqrt(d))))
                e0=y0[ix]-b0[ix];e1=y1[ix]-b1[ix]
                t=np.r_[.5*np.sqrt(m)*(e0+e1),.5*np.sqrt(d)*(e1-e0)]
                norm=(T*T).sum(0)+self.lam
                use=[0]
                for count in range(self.nterm+1):
                    U=T[:,use];w=np.linalg.solve(U.T@U+self.lam*np.eye(len(use)),U.T@t)
                    if count==self.nterm:break
                    resid=t-U@w;score=np.square(T.T@resid)/norm;score[use]=0
                    if np.max(score)<=1e-14:break
                    use.append(int(np.argmax(score)))
                self.co[key]=dict(terms=[cuts[i] for i in use],w=w.tolist(),n=int(ix.sum()))
    def predict(self,t,goal,nom,b):
        v=b.copy()
        for goal0 in (1,2):
            ix=goal==goal0
            for a in range(4):
                rec=self.co.get(f'{goal0}:{a}')
                if rec is not None and ix.any():v[ix,a]+=matrix(t[ix],rec['terms'])@np.asarray(rec['w'])
        v=np.clip(v,-1.,1.);v[np.arange(len(v)),nom]=0.;return v
class Beliefs:
    def __init__(self,cfg):
        self.hist=[];self.h={k:Sparse(k=='linked',cfg['ridge'],cfg['n_terms']) for k in ('point','linked')};self.tr={k:Trust(cfg['ridge']) for k in ('old','point','linked')}
    def fit(self):
        if self.hist:
            data=tuple(np.asarray(z) for z in zip(*self.hist))
            for m in self.h.values():m.fit(*data)
    def decisions(self,t,g,nom,prior,allow,inc,ret):
        vs=dict(old=prior,**{k:m.predict(t,g,nom,prior) for k,m in self.h.items()});acts=dict(current=inc,retained387=ret);gs={}
        for k,v in vs.items():
            a=pick(v,allow);acts[k]=a;x=design(v,inc,a,g);gs[k]=x;acts['checked_'+k]=self.tr[k].vote(x,a,inc)
        return vs,acts,gs
    def pack(self):return dict(n_pairs=len(self.hist),hypotheses={k:m.co for k,m in self.h.items()},trust={k:dict(n=m.n,w=m.w.tolist()) for k,m in self.tr.items()})
