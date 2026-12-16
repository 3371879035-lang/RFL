"""Only numerical fitting and held-out selection. No simulator or policy imports."""
import numpy as np
from exclusive import fit,project,logreg
def review(x,y,idx):
 # One challenger method, fixed inner fit, two independent validation samples.
 v=[]
 for t in (0,1):
  mask=(idx%2==t);d=y[mask]-x[mask]
  v.append(dict(n=len(d),total=float(d.sum()),nonzero=int((d!=0).sum()),old=float(x[mask].sum()),new=float(y[mask].sum())))
 return dict(halves=v,ok=all(a['nonzero']>=3 and a['total']>0 for a in v))
def estimate_rank(rows,g,arm):
 train=rows[:1024]
 if arm!='s':model=fit(train,g)
 else:
  X=np.concatenate([r[0][g] for r in train]);Y=np.concatenate([r[1] for r in train])
  model={'geo':g,'absolute':logreg(X,np.full(len(X),Y.shape[1]),Y.sum(1))}
 data=[]
 for z,y,raw in rows[1024:]:
  G=y.sum(1)-y[0].sum()
  vals=[]
  for v in [raw,project(None if arm=='s' else z[0][:,1:16],z,model)]:
   j=int(v.argmax())
   vals.append(int(G[j]))
  data.append(vals)
 u=np.array(data);info=review(u[:,0],u[:,1],np.arange(len(u))//2)
 return dict(enabled=info['ok'],model=model,selection=info)
def regression(X,Y):
 return np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@Y)
def estimate_memory(Z):
 # Columns: root index,final,disagrees,direct,no capture for next actual practice,
 # savings over remaining block,final escape,context ...
 report=[];models=[]
 for mode in (0,1):
  j=np.where(Z[:,1]==mode)[0]
  z=Z[j];x=z[:,7:];idx=z[:,0].astype(int);y=z[:,3:7];mask=z[:,2]>0
  # terminal: independent escape. Else equally average immediate, per-256-step cost,
  # and terminal performance. A tie goes to history-free scoring.
  utility=y[:,0] if mode else y[:,[1,2,3]].mean(1)
  held=(idx//64)%5==4
  pred=np.zeros_like(y)
  for k in range(5):
   v=(~held&((idx//16)%4==k)) if k<4 else held
   fit=mask&~held&~v
   pred[v]=x[v]@regression(x[fit],y[fit])
  mem=(pred[:,0] if mode else pred[:,[1,2,3]].mean(1))>0
  # compare to original all-memory strategy on the same menu
  stats=[]
  for h in (~held,held):
   a=h&mask
   gain=(mem[a].astype(float)-1)*utility[a]
   stats.append(dict(eligible=int(a.sum()),fallback=int((~mem[a]).sum()),diff=float(gain.sum()),
    active=int(np.count_nonzero(gain)),sum=y[a].sum(0).tolist(),rejected=y[a&~mem].sum(0).tolist(),
    folds=[float(((mem.astype(float)-1)*utility)[a&((idx//16)%4==k)].sum()) for k in range(4)]))
  # Decisions calibrated by gain over no-history scoring (not prediction error)
  methods={}
  for tag,allow in [('always',np.ones(len(mem),bool)),('adaptive',mem)]:
   v=utility*allow*mask
   inner=v[~held];outer=v[held]
   fold=[float(v[((idx//16)%4==k)&~held].sum()) for k in range(4)]
   ready=np.count_nonzero(inner)>=12 and sum(t>1.e-10 for t in fold)>=3 and inner.sum()>inner.std(ddof=1)*len(inner)**.5
   methods[tag]=dict(folds=fold,inner=float(inner.sum()),outer=float(outer.sum()),eligible=bool(ready),positive=bool(outer.sum()>1.e-10 and np.count_nonzero(outer)>=3))
  pick=max(methods,key=lambda k:methods[k]['inner'] if methods[k]['eligible'] else -np.inf)
  tag=pick if methods[pick]['eligible'] and methods[pick]['positive'] else 'local'
  report.append(dict(samples=stats,methods=methods))
  models.append(dict(mode=tag,w=regression(x[mask],y[mask]).tolist()))
 return dict(rules=models,review=report)
