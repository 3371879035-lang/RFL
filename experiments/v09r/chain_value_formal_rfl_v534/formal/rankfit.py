"""Stage-specific ensemble training only: root cross-fitting centered within each seven-slot menu."""
import numpy as np
from post534 import fit
from switch534 import nomination,design
def fit_rank(rows,grades):
 coefficients={}
 for k in ['r','s','r_summary','s_summary','d']+[a+b for a in 'rsd' for b in ('_none','_all')]:
  bind=[];X=[];Y=[]
  for g,(q,y,_) in zip(rows,grades,strict=True):
   if k not in g['arms']:continue
   c=g['arms'][k];assert c['q']==q
   p=1/(1+np.exp(-np.clip(c['out'].astype(float),-30,30)))
   z=design(p,g['v']['bit'])
   dy=((y[:,1:]==3).sum(0)-(y[:,0]==3).sum())/32-(p[1:,5]-p[1:,6])
   bind.append(g['r']%4);X.append(z);Y.append(dy-dy.mean())
  ix=np.asarray(bind);X=np.stack(X);Y=np.stack(Y)
  coefficients[k]=np.stack([fit(X[ix!=i].reshape(-1,7),Y[ix!=i].ravel())[1:] for i in range(4)])
 np.savez('rank.npz',**coefficients)
 for g in rows:
  for k,u in g['arms'].items():
   u.update(nomination(u['out'],u['q'],g['v']['bit'],coefficients[k][g['r']%4]))
