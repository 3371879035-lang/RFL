import numpy as np
from scipy.special import expit,logit
def estimates(allx,Y):
 X=allx[:,:26]
 # Conditional flip-rate correction is for terminal nominee probability reporting ONLY.
 # Acceptance instead fits independent net value, never a tuned probability cutoff.
 fold=Y[:,0].astype(int)%4;target=Y[:,4]
 def fit(mask,design=X):
  x=design[mask];return np.linalg.solve(x.T@x+np.eye(design.shape[1]),x.T@target[mask])
 def logistic(mask):
  x=X[mask];d=Y[mask,5];c=Y[mask,6];v=np.zeros(X.shape[1])
  for step in range(20):
   q=expit(logit(np.clip(x[:,3],1.e-6,1-1.e-6))+x@v)
   v-=np.linalg.solve(x.T@((q*(1-q)*d)[:,None]*x)+10*np.eye(len(v)),x.T@(d*q-c)+10*v)
  return v
 # Calibrate prospective failure of current incumbent (<= 3 escapes per 12).
 def adverse(mask):
  X0=Y[mask,8:22];t=Y[mask,22];v=np.zeros(X0.shape[1]);reg=np.eye(len(v));reg[0,0]=1.e-5
  for _ in range(15):
   pr=expit(X0@v)
   v+=np.linalg.solve(X0.T@((pr*(1-pr))[:,None]*X0)+reg,X0.T@(t-pr)-reg@v)
  return v
 natural=Y[:,0]<1536
 usable=Y[:,25]>0
 terminal=(Y[:,1]==1)&natural
 iv=np.zeros(len(Y))
 pred=np.zeros((len(Y),3));pred[:,0]=Y[:,3]
 # every root votes once via a model excluding all labels at that root
 hold=np.ones(len(Y),bool)
 for i in range(4):
  test=fold==i
  train=~test & usable
  iv[test]=expit(Y[test,8:22]@adverse(train&terminal))
  pred[test,1]=X[test]@fit(train&natural)
  pred[test,2]=allx[test]@fit(train,allx)
 winner={};report={}
 for i,key in enumerate(('local','first','verified','other')):
  for f in (0,1):
   k=key+str(f);mask=hold&usable&(Y[:,23]==i)&(Y[:,1]==f)
   actual=target[mask];p=pred[mask]
   gain=(actual[:,None]*(p>0)).sum(0)
   err=((p-actual[:,None])**2).sum(0)
   names=['raw','natural','typed']
   leader=int(np.argmax(gain))
   gaps=actual[:,None]*((p[:,leader,None]>0).astype(float)-(p>0))
   se=gaps.std(0,ddof=1)*len(actual)**.5 if len(actual)>1 else np.zeros(3)
   close=np.flatnonzero(gain[leader]-gain<=se+1e-12)
   best=min(close,key=lambda j:(err[j],-gain[j],j))
   winner[k]=names[best]
   report[k]=dict(effective=(gaps!=0).sum(0).tolist(),leader=names[leader],se=se.tolist(),n=int(mask.sum()),gain=gain.tolist(),sse=err.tolist(),rejected=(actual.sum()-gain).tolist())
 return dict(invalid=adverse(terminal).tolist(),invalid_brier=float(np.mean((iv[terminal]-Y[terminal,22])**2)),n=len(Y),winner=winner,competition=report,natural=fit(natural&usable).tolist(),typed=fit(usable,allx).tolist(),flip=logistic(terminal).tolist()),pred
