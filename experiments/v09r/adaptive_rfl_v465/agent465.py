"""Public anonymous tensor actor: no generator, incumbent, physical policy definitions, ROOT or grader."""
import numpy as np
FEE=.012
def norm(a):return a/a.sum()
class Agent:
 def __init__(self,M,x,mem,slopes,mode='adaptive'):
  self.M=M;self.x=x;self.slopes=slopes;self.mode=mode;self.h=[];self.wd=False
  k=np.exp(-.6*(M.x[:,:3]!=x[:3]).sum(1));mass=k@M.I;pi=norm(mass);ii,jj=M.nb.T
  N=M.I[ii].T@(k[ii,None]*M.I[jj]);T=(N+6*M.globalT)/(N.sum(1,keepdims=True)+6)
  valid=mem is not None and mem['scope']==x[1:3] and mode!='clear'
  self.ww=np.array(mem['weights'] if valid else [.25,.5,.25])
  if mode=='static':self.ww=np.array([0.,1.,0.])
  obs=1 if x[3] is None else np.exp(-1.1*(M.x[:,3]!=x[3][0])-.7*np.sum(M.x[:,4:]!=x[3][1:],axis=1))
  bs=[]
  for j,d in enumerate((-1,0,1)):
   td=T*np.exp(d*(1-np.eye(6)));pp=np.array(mem['types'][j])@(td/td.sum(1,keepdims=True)) if valid else pi
   if valid and mode=='inherit':pp=np.array(mem['types'][j])
   bs.append(norm(k*pp[M.z]/mass[M.z]*obs))
  self.bs=np.stack(bs);self.c=mem['claim'] if valid else None
  self.active=self.c is not None and self.strength(self.b,self.c)>=.5
 @property
 def b(self):return self.ww@self.bs
 def strength(self,b,c):return float(b@(self.M.U[:,c[0]]>self.M.U[:,c[1]]))
 def dec(self):
  u=self.b@self.M.U
  if self.wd:u[self.c[0]]=-np.inf
  return int(np.argmax(u))
 def plan(self,t):
  M=self.M;b=self.b;v=b@M.U;pre=self.dec();joint=(b[:,None,None]*M.P).reshape(len(b),-1);EU=joint.T@M.U
  if self.active:
   bad=np.full(EU.shape[0],True) if self.wd else (M.U[:,self.c[0]]>M.U[:,self.c[1]])@joint<.5*joint.sum(0)
   EU[bad,self.c[0]]=-np.inf
  gross=EU.max(1).reshape(-1,9).sum(1)-v[pre];q=int(np.argmax(gross));g=float(gross[q]);val=g*self.slopes[t]
  return dict(pre=pre,q=q,gross=g,calibrated=val,buy=bool(val>FEE+1e-12),forecast=EU.argmax(1).reshape(-1,9)[q].tolist(),
              weights=self.ww.tolist(),p=self.strength(b,self.c) if self.c is not None else None,active=self.active)
 def evidence(self,lik):
  ev=self.bs@lik;self.ww=norm(self.ww*ev);self.bs=self.bs*lik/ev[:,None]
 def accept(self,q,y):
  self.evidence(self.M.P[:,q,y]);p=self.strength(self.b,self.c) if self.c is not None else None
  self.wd=bool(self.wd or (self.active and p<.5))
  self.h.append(dict(q=q,y=y,wd=self.wd,p=p,dec=self.dec(),weights=self.ww.tolist()))
 def finish(self):
  d=self.dec();b=self.b;c=None;foils=[]
  for h in self.h:
   i,j=map(int,self.M.q[h['q']][:2])
   if d in (i,j):
    l=j if d==i else i
    if self.strength(b,[d,l])>=.5:foils.append(l)
  if foils:c=[d,max(foils,key=lambda l:float(b@self.M.U[:,l]))]
  elif not self.wd and self.c and self.c[0]==d and self.strength(b,self.c)>=.5:c=self.c
  mem=dict(scope=self.x[1:3],types=(self.bs@self.M.I).tolist(),weights=self.ww.tolist(),claim=c,compared=[int(h['q']) for h in self.h])
  return dict(dec=d,wd=self.wd,reads=self.h,mem=mem,active=self.active,old=self.c,paid=len(self.h))

