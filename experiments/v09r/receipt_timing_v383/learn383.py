"""Request and execution are different variables. The early decision has no argument for either a future observation or the execution receipt."""
import numpy as np
from scipy.linalg import solve
ROLES=('now','plan','state','receipt','timing','same_timing_plan','structural')
def pub(obs):return np.c_[obs[:,1:8]/6.,(obs[:,8]&1)!=0,(obs[:,8]&2)!=0,np.eye(4)[obs[:,9]]]
def context(core,g,e,cmd,base,obs,local):
    z=pub(obs);return np.c_[np.ones(len(g)),g==1,e,np.eye(3)[cmd],np.eye(4)[base],core[:,48:61],z,z*np.where(g==1,1,-1)[:,None],local[:,:,0],local[:,:,2]].astype(float)
def aug(v,x):return np.c_[v,v*(2*x[:,1]-1)[:,None],*(v*x[:,j,None] for j in (6,7,8,9))]
def value(zb,z,g):return np.where((zb&~z)!=0,-1,(~zb&z&g)!=0).astype(int)
def pick(m,alias=None):
    p=np.c_[np.zeros(len(m)),m];ii=np.arange(len(p))
    if alias is not None:p[ii,np.asarray(alias)+1]=0
    a=p.argmax(1);return a,np.clip(p[ii,a],-1,1)
def regression(a,b,lam):return solve(a+lam*np.eye(len(a)),b,assume_a='pos',check_finite=False)
def obsvec(reached,live):
    out=np.zeros((len(live),14));out[:,0]=live;out[live,1:]=pub(reached[live]);return out
def word(make,idx):return np.asarray(make)[idx].astype(float)
class Stats:
    def __init__(self,x,y):self.xx=np.zeros((x,x));self.xy=np.zeros((x,y))
    def add(self,x,y):self.xx+=x.T@x;self.xy+=x.T@y
class Timing:
    def __init__(self,dx,cfg):
        self.cfg=cfg;self.dx=dx;ds=14*6;dr=4*6;dg=dx+4
        self.world=Stats(dx,14);self.executed=Stats(dx+14,4);self.main=Stats(dx,8);self.sr=Stats(ds,4);self.rr=Stats(dr,4);self.op=Stats(dg,2)
        self.sx=np.zeros((ds,dx));self.rx=np.zeros((dr,dx));self.rs=np.zeros((dr,ds));self.wm=np.zeros((dx,14));self.we=np.zeros((dx+14,4));self.wn=np.zeros((dx,4));self.wp=self.wn.copy();self.ws=np.zeros((ds,4));self.wr=np.zeros((dr,4));self.wg=np.zeros((dg,2));self.prev=self.wg.copy()
    def begin(self,x,base):
        n=x@self.wn;p=x@self.wp;now,bn=pick(n,base);plan,bp=pick(p);prior=np.c_[bn,bp];gx=np.c_[x,prior,now!=0,plan!=0];used=prior+gx@self.wg
        when,_=pick(used);struct,_=pick(prior);shadow,_=pick(prior+gx@self.prev)
        return dict(now=now,plan=plan,n=n,p=p,prior=prior,gx=gx,used=used,when=when,structural=struct,shadow=shadow,m=x@self.wm)
    def arrived(self,x,b,reached,live,actual):
        vec=obsvec(reached,live);ex=np.c_[x,vec];a=ex@self.we
        # Normalize an unconstrained least-squares prediction of the actual four-way execution.
        a=np.maximum(0,a)+1e-6;a/=a.sum(1,keepdims=True)
        zs=aug(vec-b['m'],x);zr=aug(np.eye(4)[actual]-a,x);state=b['p']+zs@self.ws;resp=state+zr@self.wr
        nom=np.where(live,reached[:,9],0);st=pick(state,nom)[0]*live;re=pick(resp,nom)[0]*live
        return dict(vec=vec,zs=zs,zr=zr,prob=a,state_scores=state,receipt_scores=resp,state=st,receipt=re,ex=ex)
    def add(self,x,b,q,act,sel,yn,yl):
        ix=np.arange(len(sel));a0=b['now'][sel];a1=q['receipt'][sel];util=np.c_[np.c_[0*ix,yn][ix,a0],np.c_[0*ix,yl][ix,a1]]
        xs=x[sel];s=q['zs'][sel];r=q['zr'][sel];self.op.add(b['gx'][sel],util-b['prior'][sel]);self.main.add(xs,np.c_[yn,yl]);self.sr.add(s,yl);self.rr.add(r,yl);self.sx+=s.T@xs;self.rx+=r.T@xs;self.rs+=r.T@s
        self.world.add(x,q['vec']);self.executed.add(q['ex'],np.eye(4)[act]);lam=self.cfg['regularizer'];self.wm=regression(self.world.xx,self.world.xy,lam);self.we=regression(self.executed.xx,self.executed.xy,lam)
        self.wn,self.wp=np.hsplit(regression(self.main.xx,self.main.xy,lam),2);self.ws=regression(self.sr.xx,self.sr.xy-self.sx@self.wp,lam);self.wr=regression(self.rr.xx,self.rr.xy-self.rx@self.wp-self.rs@self.ws,lam);self.prev=self.wg.copy();self.wg=regression(self.op.xx,self.op.xy,self.cfg['option_reg'])
        return util
    def snapshot(self):return {a:getattr(self,a) for a in ('wm','we','wn','wp','ws','wr','wg','prev')}
def commands(b,q):
    n=len(b['plan']);zero=np.zeros(n,int)
    def choose(t,late):return np.where(t==1,b['now'],np.where((t==2)&(late>0),4+late,0))
    def wait(z):return np.where(z>0,4+z,0)
    return dict(now=b['now'],plan=wait(b['plan']),state=wait(q['state']),receipt=wait(q['receipt']),timing=choose(b['when'],q['receipt']),same_timing_plan=choose(b['when'],b['plan']),structural=choose(b['structural'],q['receipt']))
