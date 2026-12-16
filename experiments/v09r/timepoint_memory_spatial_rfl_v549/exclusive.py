"""Supervised logistic contingency tables. Outcomes only supplied to fit, never inference."""
import numpy as np
from scipy.special import expit
def descriptor(p,x,t):
 # last public receipt. Raw representation also includes heading and relative XY.
 n=len(p);t=t[:,-1];u=t[:,62:70];v=t[:,78:86]
 shared=np.c_[np.ones(n),p,p-p[:1],np.tile(p[0,[0,1,7]],(n,1)),x[:,26:33],x[:,35:],t[:,26:33],t[:,61]]
 raw=np.c_[shared,x[:,33:35],t[:,71:73],t[:,75:77]]
 # norm, relative opening margin and risk changes around first divergence, no global direction.
 inv=np.c_[shared,np.linalg.norm(x[:,33:35],axis=1),t[:,70],t[:,73:75],t[:,73]-t[:,74],np.linalg.norm(t[:,75:77],axis=1),u,v-u,t[:,37:45],u-t[:,37:45]*t[:,61:62]]
 return raw,inv
def design(z):
 i,j=np.triu_indices(len(z),1)
 diff=z[i]-z[j]
 return i,j,np.c_[np.ones(len(i)),abs(diff),.5*(z[i]+z[j])],diff
def logreg(X,n,y):
 w=np.zeros(X.shape[1]);reg=2*np.eye(len(w))
 for _ in range(16):
  p=expit(X@w);d=np.linalg.solve(X.T@((p*(1-p)*n)[:,None]*X)+reg,X.T@(y-p*n)-reg@w)
  w+=d
  if np.max(abs(d))<1.e-7:break
 return w.tolist()
def fit(rows,g):
 count=[];xs=[];ds=[]
 for r in rows:
  z=r[0][g];y=r[1].astype(int)
  i,j,x,d=design(z)
  if not len(i):continue
  xs.append(x);ds.append(d)
  pair=(i>0)[:,None];A=y[0];diff=y[i]!=y[j]
  win=y[i]>y[j]
  # index 0 is incumbent: reversal target is incumbent wins, converted back at inference.
  groups=[]
  for cond,v in [(~pair,win),(pair&(A==0),win),(pair&(A==1),~win)]:
   e=np.broadcast_to(cond,diff.shape)
   groups.extend([e.sum(1),(diff&e).sum(1),(diff&e&v).sum(1)])
  count.append(np.stack(groups,1))
 X,D,T=map(np.concatenate,(xs,ds,count))
 heads=[]
 for k in (0,3,6):
  n,c,u=T[:,k:k+3].T;assert np.all((n>=c)&(c>=u))
  heads.append([logreg(X,n,c),logreg(D,c,u)])
 return {'geo':g,'heads':heads,'events':T.sum(0).tolist()}
def project(p,features,model,detail=False):
 z=features[model['geo']]
 if 'absolute' in model:
  u=expit(z@model['absolute'])
  return u-u[0]
 i,j,X,D=design(z)
 n=len(z);vals=[]
 for a,b in model['heads']:
  flip=expit(X@a);direction=expit(D@b)
  vals.append((flip,direction,flip*(2*direction-1)))
 # first n-1 rows are incumbent against each challenger
 anchor=-vals[0][2][:n-1]
 mat=np.zeros((n-1,n-1));k=i>0
 mat[i[k]-1,j[k]-1]=(1-p[0,0])*vals[1][2][k]-p[0,0]*vals[2][2][k]
 # least-squares projection of the antisymmetric complete graph fixing incumbent value zero
 result=np.r_[0.,(anchor+(mat-mat.T).sum(1)+anchor.sum())/n]
 if detail:return result,anchor,vals
 return result
