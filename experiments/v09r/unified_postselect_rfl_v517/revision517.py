"""Only pre/post public probabilities of the current view enter each proposal."""
import numpy as np
from functools import lru_cache

FIT={'Full':('r','Pre'),'StrongFull':('s','StrongPre'),'Summary':('d','SummaryPre')}
TEST={**FIT,**{k:('r','Pre') for k in ('Mismatch','Repeat','Internal')}}
def pair(u,v):
 i=int(u.argmax());j=int(v.argmax())
 margin=lambda x:float(x.max()-np.partition(x,-2)[-2])
 return i,j,np.array([v[j]-v[i],v[j],v[i],margin(v),u[i]-u[j],u[i],u[j],margin(u),v[j]-u[j],v[i]-u[i]])
def nomination(row,k,pre):
 f=row['f'];pred=row['pred']
 return pair(pred[pre][f,2],pred[k][f,2])
@lru_cache(None)
def coefficients():
 with np.load('revision.npz') as z:return dict(z)
def submit(row):
 weights=coefficients()
 decisions={}
 for k,(arm,pre) in TEST.items():
  if k not in row['pred']:continue
  i,j,x=nomination(row,k,pre)
  val=float((weights[arm]@np.r_[1.,x]).mean()) if i!=j else 0.
  decisions[k]=dict(i=i,j=j,x=x,price=val,pick=j if val>0 else i)
 return decisions
def fit(samples,truth):
 from post517 import fit as ridge
 models={}
 for k,(arm,pre) in FIT.items():
  data=[]
  for (root,f,nom),g in zip(samples,truth,strict=True):
   i,j,x=nom[k]
   if i!=j:
    y=g[0][:,f,2].astype(float)
    data.append((root%4,x,(y[:,j]-y[:,i]).mean()))
  fold,X,Y=map(np.asarray,zip(*data))
  models[arm]=np.stack([ridge(X[fold!=h],Y[fold!=h]) for h in range(4)])
 np.savez('revision.npz',**models)
if __name__=='__main__':
 from plant517 import jobs,read,dump,seal,put,sha,check,time
 import panelA
 check('lockG.json')
 rows=jobs(panelA.plan,read('roots.json')['revision'])
 assert all('decisions' not in p for p in rows)
 offers=[(p['r'],p['f'],{k:nomination(p,k,pre) for k,(_,pre) in FIT.items()}) for p in rows]
 dump('G.plan',rows);dump('G.offers',offers)
 seal('G.seal',['lockG.json','G.plan','G.offers'])
 put('G.open',dict(time=time.time(),seal=sha('G.seal')))
 truth=jobs(panelA.grade,rows);dump('G.grade',truth)
 fit(offers,truth)
 seal('G.finish',['G.open','G.grade','revision.npz'])
