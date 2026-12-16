"""Out-of-group mismatch audit. No simulator/learner import. Never calls a grading procedure."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from scipy.special import expit
def nuisance(entry,space):
 x=np.asarray(entry);s=np.asarray(space);r=s[:,[8,11,27]];clear=np.r_[x[0,12:20],x[0,8],x[0,11]];other=np.r_[s[0,12:20],s[0,8],s[0,11]]
 return np.r_[np.mean(r,axis=0),np.std(r,axis=0),np.mean(np.all(s[:-1]==s[1:],1)),np.abs(x[0,:2]-s[0,:2]),np.abs(clear-other),np.abs(x[:2,12:20]-s[:2,12:20]).mean(),np.abs(x[:,5].mean()-s[:,5].mean()),abs(x[:,21].mean()-s[:,21].mean())]
def detect(matched):
 features=[];group=[];label=[]
 for j,pair in enumerate(matched):
  for x,y in (pair,pair[::-1]):
   for i,a in enumerate((x,y)):
    features.append(nuisance(x['pre']['seq'],a['ans']['seq']));label.append(i);group.append(j)
 if len(matched)<5:return dict(auc=None,n=len(matched))
 X=np.array(features);Y=np.array(label);fold=np.array(group)%5;pred=np.zeros(len(Y))
 for j in range(5):
  train=fold!=j;test=~train;U=X[train];Z=(X-U.mean(0))/np.maximum(.01,U.std(0));A=Z[train];b=Y[train]
  def fun(w):
   p=A@w;return np.sum(np.logaddexp(0,p)-b*p)+2*w@w,A.T@(expit(p)-b)+4*w
  w=minimize(fun,np.zeros(Z.shape[1]),jac=True).x;pred[test]=Z[test]@w
 n=int(Y.sum());auc=float((rankdata(pred)[Y==1].sum()-n*(n+1)/2)/n**2)
 return dict(auc=auc,two_sided=max(auc,1-auc),n=len(matched),features=X.shape[1])

