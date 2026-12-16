"""Audit all four fits using the archived 32 tapes and centered cross-products only."""
from audit534 import read,raw,sha,save
import numpy as np
def check_rank(P,Y):
 results={}
 with np.load('rank.npz') as m:
  for arm in ['r','s','r_summary','s_summary','d']+[a+b for a in 'rsd' for b in ('_none','_all')]:
   x=[];y=[];ids=[]
   for g,(q,b,_) in zip(P,Y,strict=True):
    if arm not in g['arms']:continue
    v=g['v']['bit'];p=1/(1+np.exp(-np.clip(g['arms'][arm]['out'].astype('d'),-30,30)))
    C=p[1:][:,[5,6,6+v,9-v,v-1,2-v,2] if v in (1,2) else [5,6,7,8,0,1,2]]
    t=(b[:,1:]==3).mean(0)-(p[1:,5]-p[1:,6])
    x.append(C-C.mean(0));y.append(t-t.mean());ids.append(g['r'])
   assert len(set(ids))==len(ids)
   X=np.array(x);T=np.array(y);fold=np.array(ids)%4
   for k in range(4):
    D=X[fold!=k].reshape(-1,7);t=T[fold!=k].ravel()
    sig=D.std(0);sig[sig==0]=1
    D=D-D.mean(0)
    beta=np.linalg.solve(D.T@D+len(t)*.05*np.diag(sig**2),D.T@(t-t.mean()))
    np.testing.assert_allclose(beta,m[arm][k],rtol=1.e-6,atol=1.e-8)
   results[arm]=dict(n=len(ids),folds=np.bincount(fold),coefficients=m[arm])
 save('rank.audit',dict(hash=sha('rank.npz'),check=results))
