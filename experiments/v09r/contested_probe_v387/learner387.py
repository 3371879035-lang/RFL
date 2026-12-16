"""Portable learner. Only record() receives post-intervention facts. A query is never itself an instruction to deploy."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from itertools import combinations
PAIRS=np.array(list(combinations(range(-1,4),2)),int)
def cat(rows):return tuple(np.concatenate(v,axis=0) for v in zip(*rows))
def pick(v,allow):
    return np.c_[np.zeros(len(v)),np.where(allow,v,-np.inf)].argmax(1)-1
def choiceprobs(m,sd,allow,draw):
    vals=m[:,:,None]+sd[:,:,None]*draw
    c=np.concatenate((np.zeros((len(m),1,draw.shape[-1])),np.where(allow[:,:,None],vals,-np.inf)),axis=1).argmax(1)
    return np.stack([(c==v).mean(1) for v in range(5)],1)
def take(v,ids,actions):return np.where(actions>=0,v[ids,actions.clip(0)],0.)
def sqdist(x,p):
    return np.maximum(0.,(x*x).sum(1)[:,None]+(p*p).sum(1)[None,:]-2*x@p.T)
class Learner:
    fields=('center','radius','centers','active','anchor_ids','anchor_y','marker','m0','gap','varold','W','V','noise','gxx','gxy','gw')
    def __init__(self,h,cfg):
        # X, action, signed Y, all public paired markers, factual ID, historically issued residual.
        self.hist=h;self.cfg=cfg;X,A,Y,M,root,res=h;self.center=X.mean(0);d=X.shape[1];self.dim=1+d+12
        dist=((X[1:]-X[:-1])**2).sum(1);self.radius=float(np.median(dist[dist>0]))
        self.gxx=cfg['gate_lam']*np.eye(1+d);self.gxy=np.zeros(1+d);self.gw=self.gxy.copy();self.rows=[];self.fresh=0;self.refresh(True)
    def psi(self,x):return np.c_[np.ones(len(x)),(x-self.center)/np.sqrt(x.shape[1])]
    def enc(self,x,a,fac):
        sim=np.exp(-sqdist(x,self.centers[a])/(fac*self.radius));return np.c_[self.psi(x),sim*self.active[a]/np.sqrt(12)]
    def choose_anchors(self,h,a,offset):
        X,A,Y,M,ids,res=h;pool=np.flatnonzero(A==a)
        for c,lab in enumerate((-1,0,1)):
            ix=pool[Y[pool]==lab]
            if not len(ix):continue
            err=np.abs(res[ix]);i=int(ix[np.argmax(err)]);chosen=[i]
            if len(ix)>1:
                dd=((X[ix]-X[i])**2).sum(1);priority=dd*(1+err);priority[ix==i]=-1;chosen.append(int(ix[np.argmax(priority)]))
            for j,p in enumerate(chosen):
                u=offset+c*2+j;self.centers[a,u]=X[p];self.active[a,u]=True;self.anchor_ids[a,u]=ids[p];self.anchor_y[a,u]=lab
    def refresh(self,birth):
        cfg=self.cfg;D=self.dim;lam=cfg['lam'];h=self.hist;X,A,Y,marks,root,res=h
        new=cat(self.rows) if self.rows else None
        if birth:
            self.centers=np.zeros((4,12,X.shape[1]));self.active=np.zeros((4,12),bool);self.anchor_ids=np.full((4,12),-1,np.int64);self.anchor_y=np.zeros((4,12),int)
            self.marker=np.zeros(4,int);self.m0=np.zeros(4);self.gap=np.zeros(4);self.varold=np.zeros(4)
            for a in range(4):
                self.choose_anchors(h,a,0)
                if new is not None:self.choose_anchors(new[:6],a,6)
                idx=A==a;mk=marks[idx];r=res[idx]
                if new is not None:
                    si=new[1]==a;mk=np.concatenate((mk,new[3][si]));r=np.r_[r,new[5][si]]
                n1=mk.sum(0);n0=len(r)-n1;sum1=r@mk.astype(float);d=(sum1/(n1+1)-(r.sum()-sum1)/(n0+1));self.marker[a]=t=int(np.argmax(n0*n1*d*d))
                mh=marks[idx,t];ya=Y[idx];self.m0[a]=(mh.sum()+.5)/(len(mh)+1);self.gap[a]=ya[mh].sum()/(mh.sum()+1)-ya[~mh].sum()/((~mh).sum()+1);self.varold[a]=float((np.square(ya-ya.mean()).sum()+1)/(len(ya)+2))
        self.W=np.zeros((4,4,D));self.V=np.tile(np.eye(D)/lam,(4,4,1,1));self.noise=np.zeros((4,4))
        for a in range(4):
            p0=self.m0[a];prior=[self.varold[a],p0*(1-p0),self.varold[a],self.varold[a]];self.noise[a]=prior
            if new is None:continue
            z,ac,y,m,_,_,base=new;use=ac==a;x=z[use];y=y[use];ba=base[use];m=m[use,self.marker[a]]
            nb=self.enc(x,a,1.);nn=self.enc(x,a,.25)
            for j,(P,t) in enumerate([(nb,y-ba[:,0]),(nn,m.astype(float)-p0),(nn[~m],y[~m]-ba[~m,1]+p0*self.gap[a]),(nn[m],y[m]-ba[m,1]-(1-p0)*self.gap[a])]):
                if not len(P):continue
                S=cho_factor(lam*np.eye(D)+P.T@P,check_finite=False);vv=cho_solve(S,np.eye(D),check_finite=False);w=vv@(P.T@t)
                self.V[a,j]=vv;self.W[a,j]=w;self.noise[a,j]=((t-P@w)@(t-P@w)+6*prior[j])/(len(t)+6)
        self.gw=cho_solve(cho_factor(self.gxx,check_finite=False),self.gxy,check_finite=False)
    def predict(self,x,base,allow,draw=None):
        n=len(x);mu=np.empty((n,2,4));sd=mu.copy();pM=np.empty((n,4));state=np.empty((n,4,2))
        for a in range(4):
            B=self.enc(x,a,1.);N=self.enc(x,a,.25);o=self.m0[a];gap=self.gap[a];w=self.W[a];cov=self.V[a]
            v=B@w[0]+base[:,a,0];pM[:,a]=p=np.clip(o+N@w[1],0,1);st0=base[:,a,1]-o*gap+N@w[2];st1=base[:,a,1]+(1-o)*gap+N@w[3];state[:,a,0]=st0;state[:,a,1]=st1
            mu[:,0,a]=v.clip(-1,1);mu[:,1,a]=((1-p)*st0+p*st1).clip(-1,1)
            def var(j,f):return self.noise[a,j]*np.maximum(0.,np.einsum('ij,ij->i',f@cov[j],f))
            sd[:,0,a]=np.sqrt(var(0,B));sd[:,1,a]=np.sqrt((st1-st0)**2*var(1,N)+(1-p)**2*var(2,N)+p**2*var(3,N))
        g=np.clip(.5+self.psi(x)@self.gw,0,1);v=(1-g[:,None])*mu[:,0]+g[:,None]*mu[:,1]
        ret=dict(mu=mu,sd=sd,gate=g,v=v,pm=pM,state=state,choice=pick(v,allow),votes=np.stack([pick(mu[:,i],allow) for i in range(2)],1))
        if draw is not None:ret['probs']=np.stack([choiceprobs(mu[:,i],sd[:,i],allow,draw[:,i]) for i in range(2)],1)
        return ret
    def record(self,x,base,pred,ix,aa,yy,marks,ids):
        # aa,yy: n x 2; aa=-1 denotes the physically recorded common keep route.
        mu=pred['mu'];d=np.stack([take(mu[:,h],ix,aa[:,0])-take(mu[:,h],ix,aa[:,1]) for h in range(2)],1)
        obs=yy[:,0]-yy[:,1];xx=self.psi(x[ix])*(d[:,1]-d[:,0])[:,None];self.gxx+=xx.T@xx;self.gxy+=xx.T@(obs-d.mean(1))
        li,si=np.where(aa>=0);row=ix[li];a=aa[li,si];y=yy[li,si];sur=y-mu[row,0,a]
        if len(row):self.rows.append((x[row],a,y,marks[li,si],ids[row],sur,base[row,a]));self.fresh+=len(row)
        return d,obs
    def pack(self):return {s:np.asarray(getattr(self,s)) for s in self.fields}
    @classmethod
    def restore(cls,h):
        obj=cls.__new__(cls)
        for s in cls.fields:setattr(obj,s,h[s])
        return obj
def select(mode,allow,votes,probs,lot,ties,slots):
    """Plan all queries before accessing any result. Same random half in the three arms at equal credit."""
    n=len(allow);left=np.ones(n,bool);ordering=np.argsort(lot,kind='stable');aa=PAIRS[:,0];bb=PAIRS[:,1];cost=(aa>=0).astype(int)+(bb>=0).astype(int)
    ok=np.concatenate((np.ones((n,1),bool),allow),axis=1);valid=ok[:,aa+1]&ok[:,bb+1]
    scores=probs[:,0,aa+1]*probs[:,1,bb+1]+probs[:,0,bb+1]*probs[:,1,aa+1]
    rows=[];pairs=[];why=[];selq=[]
    def add(l,z,reason):
        left[l]=False;rows.append(int(l));pairs.append(int(z));why.append(reason);selq.append(float(scores[l,z]));return int(cost[z])
    def random(remaining,reason):
        for l in ordering:
            if not left[l]:continue
            possible=valid[l]&(cost<=remaining)
            if not possible.any():continue
            z=int(np.where(possible,ties[l],-1).argmax());remaining-=add(l,z,reason)
            if remaining<=0:break
        return remaining
    if slots:
        common=slots if mode=='uniform' else (slots+1)//2
        rem=slots-common+random(common,0)
        if mode!='uniform' and rem:
            if mode=='hard':
                lo=votes.min(1);hi=votes.max(1);cand=valid&(lo[:,None]==aa)&(hi[:,None]==bb);val=np.where(cand,1.,0.)
            else:cand=valid&(scores>0);val=scores
            z0=np.maximum(0,val)+ties*1e-10;js=np.flatnonzero(cand&left[:,None]);order=js[np.argsort(-z0.ravel()[js],kind='stable')]
            for flat in order:
                l,z=divmod(int(flat),len(PAIRS))
                if left[l] and cost[z]<=rem:rem-=add(l,z,1 if mode=='hard' else 2)
                if not rem:break
            if rem:random(rem,3)
    return np.array(rows,int),PAIRS[np.array(pairs,int)],np.array(why,int),np.array(selq)
