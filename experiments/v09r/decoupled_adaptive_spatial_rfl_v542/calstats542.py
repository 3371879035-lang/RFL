import numpy as np
from scipy.special import expit,logit
def estimates(X,Y):
 # Conditional flip-rate correction is for terminal nominee probability reporting ONLY.
 # Acceptance instead fits independent net value, never a tuned probability cutoff.
 fold=Y[:,0].astype(int)%4;target=Y[:,4]
 def fit(mask):
  x=X[mask];return np.linalg.solve(x.T@x+np.eye(X.shape[1]),x.T@target[mask])
 def logistic(mask):
  x=X[mask];d=Y[mask,5];c=Y[mask,6];v=np.zeros(X.shape[1])
  for step in range(20):
   q=expit(logit(np.clip(x[:,3],1.e-6,1-1.e-6))+x@v)
   v-=np.linalg.solve(x.T@((q*(1-q)*d)[:,None]*x)+10*np.eye(len(v)),x.T@(d*q-c)+10*v)
  return v
 # Calibrate prospective failure of current incumbent (<= 3 escapes per 12).
 def adverse(mask):
  X0=Y[mask,8:-1];t=Y[mask,-1];v=np.zeros(X0.shape[1]);reg=np.eye(len(v));reg[0,0]=1.e-5
  for _ in range(15):
   pr=expit(X0@v)
   v+=np.linalg.solve(X0.T@((pr*(1-pr))[:,None]*X0)+reg,X0.T@(t-pr)-reg@v)
  return v
 terminal=Y[:,1]==1
 iv=np.zeros(len(Y))
 pred=np.zeros(len(Y))
 for i in range(4):
  iv[fold==i]=expit(Y[fold==i,8:-1]@adverse((fold!=i)&terminal))
  pred[fold==i]=X[fold==i]@fit(fold!=i)
 raw=target[Y[:,3]>0].sum();cal=target[pred>0].sum();rejected=target[pred<=0].sum()
 return dict(invalid=adverse(terminal).tolist(),invalid_brier=float(np.mean((iv-Y[:,-1])**2)),n=len(Y),raw=raw,calibrated=cal,rejected=rejected,coef=fit(slice(None)).tolist() if cal>=raw and rejected<=0 else None,flip=logistic(Y[:,1]==1).tolist()),pred
