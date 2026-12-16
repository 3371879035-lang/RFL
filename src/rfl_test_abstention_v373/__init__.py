"""Costed disconfirmation of one's own abstentions. Hypothetical and observed updates are separate."""
import numpy as np
from scipy.linalg import solve

def choose(v,tie):return (v>0)|((v==0)&tie)
def plan(v,coins,price,slate):
    q=np.zeros(len(v),bool)
    for j in range(0,len(q),slate):
        sl=slice(j,j+slate);u=v[sl];order=np.lexsort((coins[sl],-u))
        q[j+order[u[order]>price][:len(u)//2]]=True
    return q
def matched(q,coins,slate):
    r=np.zeros(len(q),bool)
    for j in range(0,len(q),slate):
        sl=slice(j,j+slate);r[j+np.argsort(coins[sl],kind='stable')[:int(q[sl].sum())]]=True
    return r
def solve_(a,y):return solve(a,y,assume_a='pos',check_finite=False)
def common(q,coins,slate):
    m=q.copy()
    for j in range(0,len(m),slate):
        sl=slice(j,j+slate);cand=np.flatnonzero(~q[sl])
        if len(cand):m[j+cand[np.argmin(coins[sl][cand])]]=True
    return m
class RevisableGate:
    def __init__(self,d,ridge,prior_switch,prior_nonzero):
        self.A=ridge*np.eye(d);self.r=np.zeros(d);self.inv=np.eye(d)/ridge;self.w=np.zeros(d)
        self.seen=0;self.nz=0;self.old_n=prior_switch;self.old_nz=prior_nonzero
    def learn(self,z,m0,switch,delta):
        x=z[switch];d=delta[switch];self.A+=x.T@x;self.r+=x.T@(d-m0[switch]);self.w=solve_(self.A,self.r);self.inv=solve_(self.A,np.eye(len(self.w)))
        self.seen+=len(d);self.nz+=int(np.count_nonzero(d))
    @property
    def rho(self):return (1+self.nz+self.old_nz)/(2+self.seen+self.old_n)
    def global_w(self):
        return solve_(self.A[:2,:2],self.r[:2])
def effective(z,w):return z[:,:len(w)]@w
def gate(z,m0,b,w):return b*np.clip(m0+effective(z,w),-1,1)

def test_scores(z,m0,b,denied,mem,price):
    # j is a candidate factual trial. Expected decision regret on other available public peers.
    raw=m0+z@mem.w;mu=np.clip(raw,-1,1);K=z@mem.inv@z.T;v=b*mu;q=v>price
    values=np.zeros(len(b));reduction=values.copy()
    for j in np.flatnonzero(denied&(b>0)):
        peer=denied.copy();peer[j]=False
        if not peer.any():continue
        k=K[peer,j];den=1+K[j,j];step=k/den;rho=max(mem.rho,abs(mu[j]))
        prob=np.array([(rho-mu[j])/2,1-rho,(rho+mu[j])/2])
        branches=np.clip(raw[peer,None]+step[:,None]*(np.array([-1.,0.,1.])-raw[j]),-1,1)*b[peer,None]-price
        regret=np.maximum(branches,0)-q[peer,None]*branches
        values[j]=b[j]*np.mean(regret@prob)
        reduction[j]=b[j]*np.mean((b[peer]*k)**2)/den
    return values,reduction
def tickets(z,m0,b,base,decisions,mem,coin,price,slate):
    names=('random','leverage','test');out={a:np.zeros(len(b),bool) for a in names};v=np.zeros(len(b));r=v.copy();opps=0
    for j in range(0,len(b),slate):
        sl=slice(j,j+slate);pool={a:np.flatnonzero(~base[sl]&~decisions[a][sl]) for a in names}
        if not all(map(len,pool.values())) or not any(np.any(b[sl][ii]>0) for ii in pool.values()):continue
        opps+=1;v[sl],r[sl]=test_scores(z[sl],m0[sl],b[sl],~decisions['test'][sl],mem,price)
        for a,ii in pool.items():
            c=coin[sl][ii];bb=b[sl][ii]
            keys=(c,) if a=='random' else (c,-bb) if a=='leverage' else (c,-bb,-r[sl][ii],-v[sl][ii])
            out[a][j+ii[np.lexsort(keys)[0]]]=True
    return out,v,r,opps

class ReplyMemory:
    def __init__(self,d,ridge,specific):
        self.ridge=ridge;self.specific=specific;self.A=np.zeros((5,d,d));self.r=np.zeros((5,d));self.G=ridge*np.eye(2);self.g=np.zeros(2)
    def initial(self):
        return np.zeros_like(self.r),np.zeros(2)
    def observe(self,h,oldm,s,y,sw,delta,pred_c):
        for t in range(5):
            q=s==t;v=h[q];self.A[t]+=v.T@v;self.r[t]+=v.T@(y[q]-oldm[q,t])
        a=np.column_stack((np.ones(sw.sum()),pred_c[sw]));self.G+=a.T@a;self.g+=a.T@(delta[sw]-pred_c[sw])
    def proposal(self):
        d=self.r.shape[1];w=solve_(self.A.sum(0)+self.ridge*np.eye(d),self.r.sum(0))
        return np.stack([solve_(a+self.specific*np.eye(d),y+self.specific*w) for a,y in zip(self.A,self.r)]),solve_(self.G,self.g)
def reply(z,old,m0,tie,freq,par):
    each,w=par;m=np.clip(old['m']+z@each.T,-1,1);avg=m@freq;a0=choose(avg,tie);a=choose(m,tie[:,None]);dif=a.astype(int)-a0[:,None].astype(int)
    b=np.abs(dif)@freq;v=(dif*m)@freq;eta=np.divide(v,b,out=np.zeros_like(b),where=b>0)
    prior=np.clip(eta+np.where(old['b']>0,m0-old['eta'],0.),-1,1);g=b*np.clip(prior+w[0]+w[1]*prior,-1,1)
    return dict(m=m,a0=a0,a=a,b=b,value=g,prior=prior)
def act(a0,a,q,notice):
    out=a0.copy();j=np.flatnonzero(q);assert ((notice[j]>=3)&(notice[j]<=7)).all()
    out[j]=a[j,notice[j]-3];return out
