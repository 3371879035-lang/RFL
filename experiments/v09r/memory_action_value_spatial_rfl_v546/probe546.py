"""Map splits are used only in diagnostics. Nothing here enters training."""
from pathlib import Path
from audit546 import ci,read
import numpy as np,json,pickle
from exclusive import project
def diag(rows,model):
 g=model['geo']
 X=[];score=[];pairs=[]
 for (z,y,p,r,strict,prior) in rows:
  if len(p)<2:continue
  q=[a.copy() for a in z]
  v,a,t=project(p,q,model,True)
  j=1+v[1:].argmax();hits=y.sum(1)
  X.append(z[g].mean(0))
  if not g:q[0][:,-6:]=0 # mask signed offset, heading & relative vector
  else:q[1][:,-32:]=0 # mask first-divergence dynamics & trajectory statistics
  alt=project(p,q,model)
  k=1+alt[1:].argmax()
  i,l=np.triu_indices(len(y),1)
  for h,(flip,direction,_) in enumerate(t):
   cond=[(i==0)[:,None],(i>0)[:,None]&(y[0]==0),(i>0)[:,None]&(y[0]==1)][h]
   m=np.broadcast_to(cond,(len(i),16));change=m&(y[i]!=y[l]);w=change&((y[i]<y[l]) if h==2 else (y[i]>y[l]))
   pairs.append((h,m.sum(),(flip[:,None]*m).sum(),change.sum(),(direction[:,None]*change).sum(),w.sum(),(w==change*(direction[:,None]>.5))[change].sum(),((direction[:,None]-w)**2*change).sum()))
  score.append([int(strict),hits[j]-hits[0],hits[k]-hits[j],j!=k,np.mean(abs(v-alt)),hits.max()-hits[0]])
 s=np.array(score);a=np.array(pairs)
 ret=dict(n=len(s),strict=s[s[:,0]==1].sum(0).tolist(),all=s.sum(0).tolist(),mask_delta=ci(s[:,2]),pairs={})
 for h in range(3):
  _,n,c0,c,u0,u,correct,brier=a[a[:,0]==h].sum(0)
  ret['pairs'][h]=dict(n=n,flip=c,pred_flip=c0/n,rate=c/n,pred_dir=u0/c,dir=u/c,correct=correct/c,brier=brier/c)
 return ret,np.stack(X)
if __name__=='__main__':
 rows=pickle.loads(Path('pilot_0.pkl').read_bytes())
 out=[]
 for model in read('pilot_fit.json'):
  seen,a=diag(rows[1::2],model);held,b=diag(rows[::2],model)
  std=np.vstack([a,b]).std(0)
  smd=np.abs(a.mean(0)-b.mean(0))/np.maximum(std,1.e-8)
  out.append(dict(held=held,seen=seen,smd_mean=smd.mean(),smd_max=smd.max(),arg=int(smd.argmax())))
  print(model['geo'],[(q['strict'],round(q['pairs'][1]['correct'],3)) for q in [seen,held]])
 Path('PROBE.json').write_text(json.dumps(out,indent=1,allow_nan=False))
