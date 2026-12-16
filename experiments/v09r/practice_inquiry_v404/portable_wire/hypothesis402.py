"""Question acquisition learned from whether real practice made a partial interventional explanation more accurate."""
import numpy as np
VEC=np.array([[0,-1,1,0,0,0,0],[0,-1,0,1,0,0,0],[0,1,-1,-1,1,0,0],[0,0,0,0,0,-1,1]],float)
NAMES=('early','late','interaction','new_rule')
def hypotheses(can):
 H=VEC@np.eye(7)[can];active=np.zeros(4,bool);seen=set()
 for k,v in enumerate(H):
  if np.any(v):
   key=tuple(v if v[np.flatnonzero(v)[0]]>0 else -v)
   if key not in seen:seen.add(key);active[k]=True
 return H,active
def calc(c,pairs,m,C,R):
 H,on=hypotheses(c);a,b=np.asarray(pairs).T;d=np.eye(7)[a]-np.eye(7)[b];cov=d@C;cv=(cov*d).sum(1);rv=(d@R*d).sum(1);den=cv+rv;qvar=cov@H.T;K=qvar/den[:,None];cross=qvar*K;inf=cross[:,on].mean(1);prior=H@m;hv=np.diag(H@C@H.T);hr=np.diag(H@R@H.T);f=np.column_stack([np.eye(7)[a],np.eye(7)[b],d@H.T,cv,rv,d@m,qvar,K,cross,qvar*prior,cross*hv,cross*hr,cross*np.abs(prior),inf,inf*rv,inf*cv,cv*rv])
 return dict(H=H,on=on,D=d,prior=prior,K=K,mu=d@m,features=f,inf=inf)
def predictions(Z,y):
 a=Z['D']@y;return Z['prior'][None,:]+Z['K']*(a-Z['mu'])[:,None]
def label(Z,y,actual):
 new=predictions(Z,y);g=Z['H']@actual;on=Z['on'];return ((Z['prior']-g)**2-(new-g)**2)[:,on].mean(1)
class Fit:
 def __init__(self):self.A=None;self.y=None;self.n=0
 def add(self,f,y):
  f=f-f.mean(0);y=y-y.mean();A=f.T@f/len(y);b=f.T@y/len(y)
  if self.A is None:self.A=A;self.y=b
  else:self.A+=A;self.y+=b
  self.n+=1
 def weights(self,r):return np.linalg.solve(self.A+np.eye(len(self.y))*r,self.y)
def whole(m,C,R,d,val):
 p=C@d;return m+p*((val-d@m)/(d@(C+R)@d)),C-np.outer(p,p)/(d@(C+R)@d)
def mse(ys,p,on):
 # Product between errors on two disjoint held-suffix averages. Its expectation is squared error w.r.t. conditional mean.
 h=len(ys)//2
 return np.mean(((p-ys[:h].mean(0))*(p-ys[h:].mean(0)))[...,on],axis=-1)

