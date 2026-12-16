"""Out-of-group mismatch audit. No simulator/learner import. Never calls a grading procedure."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from scipy.special import expit

def nuisance(entry,a,space):
 # Only nuisance/consistency contrasts, not future utility or learner outputs.
 x=np.asarray(entry['seq']);s=np.asarray(space);r=s[:,[8,11,16]]
 end=s[-1,:2]+np.array(a['origin']);mask=s[:,[8,11]]
 return np.r_[r.mean(0),r.std(0),np.mean(np.all(s[:-1]==s[1:],1)),np.abs(x[-1,:2]-end),
  np.abs(x[:,[4,5,8,11,12,17]].mean(0)-s[:,[4,5,8,11,12,17]].mean(0)),float(np.max(abs(end))>2),
  abs(s[:,13].mean()-x[:,13].mean()),np.mean((mask>0)&(mask<1)),np.max(np.abs(np.diff(s[:,:2],axis=0)))*32/max(1,a['summary'][3]*256-a['k'])]
def detect(matched):
 features=[];group=[];label=[]
 for j,pair in enumerate(matched):
  for x,y in (pair,pair[::-1]):
   for i,a in enumerate((x,y)):
    s=np.array(x['ans']['seq']);s[:,6:13]=np.array(a['ans']['seq'])[:,6:13]
    u=s[:,6:8];z=np.linalg.norm(u,axis=1);v=np.diff(u,axis=0);h=np.diff(s[:,:2],axis=0)
    features.append(np.r_[nuisance(x['pre'],x['ans'],s),np.mean(abs(z-s[:,12])),np.max(abs(v+h*3.2)),np.corrcoef(s[:,5],s[:,12])[0,1] if s[:,5].std()>1e-5 and s[:,12].std()>1e-5 else 0]);label.append(i);group.append(j)
 if len(matched)<5:return dict(auc=None,n=len(matched))
 X=np.array(features);Y=np.array(label);fold=np.array(group)%5;pred=np.zeros(len(Y))
 for j in range(5):
  train=fold!=j;test=~train;U=X[train];Z=(X-U.mean(0))/np.maximum(.01,U.std(0));A=Z[train];b=Y[train]
  def fun(w):
   p=A@w;return np.sum(np.logaddexp(0,p)-b*p)+2*w@w,A.T@(expit(p)-b)+4*w
  w=minimize(fun,np.zeros(Z.shape[1]),jac=True).x;pred[test]=Z[test]@w
 n=int(Y.sum());auc=float((rankdata(pred)[Y==1].sum()-n*(n+1)/2)/n**2)
 return dict(auc=auc,two_sided=max(auc,1-auc),n=len(matched),features=X.shape[1])
