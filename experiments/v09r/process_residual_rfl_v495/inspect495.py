"""Post-audit diagnostics. Only reads sealed plans and outcomes."""
from audit495 import raw,ci,read,save,sha
import numpy as np
def transfer(name):
 rows=raw(name+'.plan');grades=raw(name+'.grade')
 vals=[]
 for p,(y,_) in zip(rows,grades):
  ids=p['f'];f,s=[p['pred'][k][ids,2] for k in ('Full','Summary')]
  a,b=f.argmax(),s.argmax()
  w=y[:,ids,2].astype(float).mean(0)
  # includes frozen untried candidates only
  mean=(f-s).mean()
  err=(w-s)-(w-s).mean()
  diff=f-s-mean
  gains=2*err*diff-diff**2
  d=(f[a]-f[b],s[a]-s[b],w[a]-w[b])
  pos=s.argsort()[::-1]
  vals.append([*d,a!=b,gains[pos[:2]].mean(),gains[pos[2:]].mean(),f[a]-w[a],s[b]-w[b],p['H']['bit']!=3])
 A=np.array(vals);T=A[A[:,3]>0]
 def info(a):
  return dict(n=len(a),full=a[:,0].mean(),summary=a[:,1].mean(),actual=ci(a[:,2]))
 return dict(roots=len(A),switch=info(T),fail=info(T[T[:,-1]>0]),success=info(T[T[:,-1]==0]),summary_top2=ci(A[:,4]),rest=ci(A[:,5]),fullbias=ci(A[:,6]),summarybias=ci(A[:,7]))
def online(name):
 rows=raw(name+'.plan');Y=raw(name+'.grade')
 def arm(j):
  starts=[];r=[]
  for group in rows:
   for b in group[j]['blocks']:
    a=b['log'];pay=[(i,q,v) for i,(q,v,buy) in enumerate(a) if buy]
    if pay:
     (i,q,v),(_,old,v0)=pay
     starts.append(i)
     r.append([v['bit']==3,v0['bit']==3,b['plan']==q,b['plan']==old,len(v['request'])+len(v0['request']),v['bit']==v0['bit']])
    else:starts.append(0)
  return dict(start=np.bincount(starts),counts=np.sum(r,0),n=len(r))
 def block(g):
  return [[b['loss'] for b in u['blocks']] for u in g]
 L=np.array([block(g) for g in rows])
 Z=np.stack([v[0] for v in Y])
 def bytime(j):
  return dict(less=(L[:,j]-L[:,0]).sum(0),extra=((Z[:,0]==3).astype(int)-(Z[:,j]==3)).sum((0,-1)))
 return dict(rfl=arm(0),strong=arm(1),vs_strong=bytime(1),vs_direct=bytime(3))
if __name__=='__main__':
 d={'result_sha256':sha('RESULTS.json')}
 for k in ('A','mechanism'):d[k]=transfer(k)
 for k in ('B','stream'):d[k]=online(k)
 save('diagnostics.json',d)
