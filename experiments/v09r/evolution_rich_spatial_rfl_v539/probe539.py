from space539 import *
from concurrent.futures import ProcessPoolExecutor as Pool
from scipy.stats import t
import json
B=19100000000000000
def case(x):
 split,i=x;r=root(B,3+split,i,not split)
 c=W.context(r);o=W.incumbent(c);H=[packet(o,play(c,0,o),0)]
 Q=proposals(H)[0][1:]
 if len(Q)<3:return None
 a=Q.pop(int(np.random.default_rng(r).integers(len(Q))))
 v=play(c,1,a)
 def design(z):
  x,h=inputs(H+[packet(a,z,0)],Q,'r',0)
  def matrix(k):
   m=np.concatenate([x,h[:,0,:k],h[:,1,:k]],1).astype(float)
   return m-m.mean(0)
  return [matrix(k) for k in (S,COMPACT,F)]
 row=design(v)
 if split:
  for j in range(24):
   d=play(W.context(root(B,5,i*48+2*j+i%2)),10+j,a)
   if d['y']==v['y'] and d['n']==v['n'] and d['path']!=v['path']:
    row.append(design(d)[2]);break
 y=np.array([sum(W.roll(c,2000+u,q)['y'][2] for u in range(12)) for q in Q])
 return r,row,y
def test(L):
 out={}
 for i,name in zip([0,1,3],['summary','compact','mismatch']):
  stat=[]
  for row in L:
   if i>=len(row['pred']):continue
   y=np.array(row['y'])/12;p=np.array(row['pred']);e=(p-y+y.mean())**2
   stat.append([np.mean(e[i]-e[2]),y[p[2].argmax()]-y[p[i].argmax()]])
  n=len(stat);m,z=np.mean(stat,0);se=np.std(stat,axis=0,ddof=1)[0]/np.sqrt(n)
  out[name]=dict(n=n,gain=m,top=round(z*n*12),p_adj=min(1.,3*t.sf(m/se,n-1)),lower=m-t.ppf(1-.05/3,n-1)*se)
 return out
if __name__=='__main__':
 import hashlib
 with open('E_LOCK.json','x') as f:json.dump({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ('GATE_E.md','space539.py','probe539.py','world539.py','wire539.py','policy539.dll')},f)
 with Pool(11) as pool:
  tr=list(filter(None,pool.map(case,[(0,i) for i in range(1024)],chunksize=3)))
  coef=[]
  for j in range(3):
   X=np.vstack([x[j] for r,x,y in tr]);Y=np.concatenate([(y-y.mean())/12 for r,x,y in tr])
   coef.append(np.linalg.solve(X.T@X+50*np.eye(X.shape[1]),X.T@Y))
  lines=[]
  for row in pool.map(case,[(1,i) for i in range(768)],chunksize=3):
   if row is not None:
    r,x,y=row;lines.append(dict(r=r,y=y.tolist(),pred=[(b@coef[min(i,2)]).tolist() for i,b in enumerate(x)]))
 with open('E_rows.json','x') as f:json.dump(lines,f)
 scores=dict(nfit=len(tr),all=test(lines),familiar=test([v for v in lines if v['r']%2]),held=test([v for v in lines if not v['r']%2]))
 with open('E.json','x') as f:json.dump(scores,f,indent=1)
 print(scores)

