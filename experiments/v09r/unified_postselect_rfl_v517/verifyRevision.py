"""Numerical reconstruction only. Refit on the sealed same-source offers, never mismatch labels."""
from audit517 import raw,read,chain,ci,save
import numpy as np
from functools import lru_cache
PRIMARY={'Full':('r','Pre'),'Summary':('d','SummaryPre'),'StrongFull':('s','StrongPre')}
VIEWS=dict(PRIMARY,Repeat=('r','Pre'),Internal=('r','Pre'),Mismatch=('r','Pre'))
def terms(row,name):
 f=row['f'];k,base=VIEWS[name]
 a,b=(row['pred'][q][f,2] for q in (base,name))
 u,v=np.sort(a),np.sort(b)
 i,j=int(a.argmax()),int(b.argmax())
 x=np.array([v[-1]-b[i],v[-1],b[i],v[-1]-v[-2],u[-1]-a[j],u[-1],a[j],u[-1]-u[-2],v[-1]-a[j],b[i]-u[-1]])
 return i,j,x
@lru_cache(None)
def loadw():
 with np.load('revision.npz') as weights:return dict(weights)
def evidence(p,fold=None):
 ans={}
 for k,(arm,base) in VIEWS.items():
  if k not in p['pred']:continue
  i,j,x=terms(p,k);w=loadw()[arm]
  d=w[:,0]+w[:,1:]@x
  price=float(d.mean() if fold is None else d[fold]) if i!=j else 0.
  action=j if price>0 else i
  if fold is None:
   item=p['decisions'][k]
   assert (i,j,action)==(item['i'],item['j'],item['pick'])
   assert np.array_equal(x,item['x']) and abs(price-item['price'])<1e-9
  ans[k]=(i,j,price,action,float(x[0]))
 return ans
def total(L):
 if not L:return dict(n=0)
 pred,cal,actual,plus,minus=np.array(L).T
 return dict(n=len(L),raw=pred.sum(),post=cal.sum(),actual=int(actual.sum()),rescued=int(plus.sum()),broken=int(minus.sum()),
     interval=ci(actual/24) if len(L)>1 else None)
def report(rows,grades,oof=False):
 allcases=[];data={k:[] for k in VIEWS}
 for p,g in zip(rows,grades,strict=True):
  f=p['f'];y=g[0][:,f,2].astype(int)
  assert y.shape==(24,len(f))
  decisions=evidence(p,p['r']%4 if oof else None)
  rec={}
  for k,(i,j,val,pick,gap) in decisions.items():
   base=VIEWS[k][1]
   a,b,c=map(int,y[:,[i,j,pick]].sum(0))
   rec[base]=(a,a);rec[k]=(b,c)
   if i!=j:
    diff=y[:,j]-y[:,i]
    data[k].append((24*gap,24*val,b-a,int(sum(diff>0)),int(sum(diff<0))))
  allcases.append(rec)
 stats={}
 for k,L in data.items():
  L=sorted(L)
  stats[k]=dict(all=total(L),accept=total([r for r in L if r[1]>0]),reject=total([r for r in L if r[1]<=0]),
       quartiles=[dict(all=total(group),reject=total([r for r in group if r[1]<=0])) for ix in np.array_split(np.arange(len(L)),4)
         for group in [[L[j] for j in ix]]])
 def delta(vec):
  arr=np.array(vec)
  return dict(net=arr.sum(0),raw=ci(arr[:,0]/24),post=ci(arr[:,1]/24),change=ci((arr[:,1]-arr[:,0])/24))
 contrasts={k:delta([np.subtract(r['Full'],r[k]) for r in allcases if k in r]) for k in ('Pre','Summary','Mismatch','StrongFull')}
 did=delta([np.subtract(r['Full'],r['Pre'])-np.subtract(r['Summary'],r['SummaryPre']) for r in allcases])
 return dict(n=len(rows),views=stats,contrast=contrasts,DiD=did)
def verify_g(roots):
 from verifyA import compare
 hashes=chain('G')
 rows=raw('G.plan');g=raw('G.grade');offers=raw('G.offers')
 assert [z['r'] for z in rows]==roots['revision'] and len(rows)==2048
 samples={arm:[] for arm,_ in PRIMARY.values()}
 for row,label,(r,f,nom) in zip(rows,g,offers,strict=True):
  assert 'decisions' not in row and row['r']==r and row['f']==f
  compare(row,label)
  assert set(nom)==set(PRIMARY)
  for k,(arm,pre) in PRIMARY.items():
   i,j,x=terms(row,k)
   assert nom[k][:2]==(i,j) and np.array_equal(x,nom[k][2])
   if i!=j:
    y=label[0][:,f,2].astype(float).mean(0)
    samples[arm].append((r%4,x,y[j]-y[i]))
 counts={}
 for arm,ls in samples.items():
  folds,X,Y=map(np.asarray,zip(*ls))
  counts[arm]=np.bincount(folds,minlength=4)
  assert (counts[arm]>0).all()
  for h,w in enumerate(loadw()[arm]):
   train=folds!=h;z=X[train];t=Y[train]
   sd=z.std(0);sd[sd==0]=1
   # Independent normal equations on original scale.
   residual=t-w[0]-z@w[1:]
   assert abs(residual.mean())<1e-10
   assert np.allclose(z.T@residual/len(t),.05*sd**2*w[1:],rtol=1e-7,atol=1e-10)
 return dict(hashes=hashes,folds=counts,evaluation=report(rows,g,True))
if __name__=='__main__':
 d=verify_g(read('roots.json'));save('G.audit',d)
 print('verified OOF',d['folds'],{k:s['net'] for k,s in d['evaluation']['contrast'].items()})
