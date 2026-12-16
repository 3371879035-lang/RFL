import sys,os
sys.path.insert(1,os.getcwd())
"""Offline arithmetic on sealed labels only; no controller or simulator imports."""
from audit519 import *
from verifyA import verify_episode
from verifyEnd import check_programs

def profile(x):
 n=len(x)
 out=dict(n=n)
 if n>1:
  out.update(counts=x.sum(0),first=ci((x[:,2]-x[:,0])/32),chain=ci((x[:,3]-x[:,1])/32))
 return out

def features(h):
 o=h['o'];b,l=h['pair']
 src,j,lo,hi,d=l['a'][0]
 hit=[i for i,(x,a) in enumerate(zip(o['state'],o['request'])) if a==src and lo<=(*x,i)[j]<=hi]
 seen=[i for i,a in enumerate(o['request']) if a==src]
 state=np.asarray(o['state'],float)
 p=h['score'][[b['j'],l['j']]].astype(float)
 return [*p,p[1]-p[0],*np.eye(4)[src],*np.eye(4)[d],*np.eye(9)[j],int(lo==-100),int(hi==100),
  len(hit),len(seen),hit[0],hit[-1],hit[0]-seen[0],len(hit)/len(seen),*state[0],*state[hit].mean(0),*state[seen].mean(0)]

def verify(m):
 names=['lockScope.json','S.seal','S.open','S.finish']
 a,b,c=map(check,(names[0],names[1],names[3]));op=read(names[2])
 assert a<b<=op['time']<c and op['seal']==sha(names[1])
 hashes={f:sha(f) for f in names}
 plans=raw('S.plan');grades=raw('S.grade')
 assert [h['r'] for h in plans]==m['scope_check']
 counts=[];X=[];folds=[];mask=[];same=[];half=[]
 for h,z in zip(plans,grades,strict=True):
  o=h['o'];verify_episode(o,())
  if o['bit']!=0:assert z is None and 'pair' not in h;continue
  Q=h['Q'];check_programs(o,Q);p=h['score'];b,l=h['pair']
  assert len(z)==32 and len(p)==len(Q)
  assert l['j']==max((j for j,(a,) in enumerate(Q) if a[2:4]!=(-100,100)),key=p.__getitem__)
  a=l['a'][0]
  assert b['j']==max((j for j,(q,) in enumerate(Q) if q[2:4]==(-100,100) and (q[0],q[4])==(a[0],a[4])),key=p.__getitem__)
  for t in (b,l):
   verify_episode(t['v'],t['a'])
   assert t['a']==Q[t['j']] and t['f'] in t['menu']
  for row in z:
   for v,q in zip(row,(b['a'],b['f'],l['a'],l['f']),strict=True):verify_episode(v,q)
  y=np.array([[int(v['bit']==3) for v in row] for row in z])
  counts.append(y.sum(0));half.append(y.reshape(2,16,4).sum(1))
  X.append(features(h));folds.append(h['r']%4)
  mask.append(int(b['v']['executed']!=l['v']['executed'])+int(any(row[0]['executed']!=row[2]['executed'] for row in z))*2)
  same.append(int(p[l['j']]>p[b['j']]))
 del grades,plans
 C=np.array(counts);X=np.asarray(X);F=np.array(folds);M=np.array(mask)
 result=dict(hashes=hashes,all=profile(C),by_exec={str(i):profile(C[M==i]) for i in range(4)},local_ranked_above=sum(same),folds=np.bincount(F))
 for k,name in enumerate(('first','chain')):
  y=(C[:,k+2]-C[:,k])/32;pred=y*0;null=y*0
  for f in range(4):
   tr=F!=f;mu=X[tr].mean(0);sd=X[tr].std(0);sd[sd==0]=1
   z=(X-mu)/sd;t=y[tr].mean()
   w=np.linalg.solve(z[tr].T@z[tr]+.05*sum(tr)*np.eye(X.shape[1]),z[tr].T@(y[tr]-t))
   pred[~tr]=t+z[~tr]@w;null[~tr]=t
  delta=np.where(pred>0,y,0.)
  L=np.array(half);d=L[:,:,k+2]-L[:,:,k]
  result[name]=dict(net=int(round(y.sum()*32)),wtl=[int((y>0).sum()),int((y==0).sum()),int((y<0).sum())],
    fold_advantage=ci((y-null)**2-(y-pred)**2),vs_zero=ci(y*y-(y-pred)**2),
    local_picks=int((pred>0).sum()),vs_all_broad=ci(delta),vs_all_local=ci(delta-y),
    vs_constant_choice=ci(delta-np.where(null>0,y,0.)),half_net=d.sum(0),both_positive=int((d.min(1)>0).sum()))
 plans=raw('S.pool');ys=raw('S.labels');data=raw('S.data')
 assert [h['r'] for h in plans]==m['scope'] and len(data)==sum(y is not None for y in ys)
 n=steps=nb=nl=wb=wl=0
 for h,y in zip(plans,ys,strict=True):
  o=h['o'];verify_episode(o,())
  if o['bit']!=0:assert y is None and 'Q' not in h;continue
  q=h['Q'];check_programs(o,q)
  bits,cost=y;steps+=cost
  assert bits.shape==(32,len(q)) and bits.max()<=3
  memory,x,target=data[n];n+=1
  assert x.shape==(len(q),143) and memory.shape==(16,236) and np.array_equal(target,(bits==3).mean(0))
  assert np.allclose(x[:,76],(84-len(o['state']))/84) and not np.any(x[:,82])
  broad=np.array([a[0][2:4]==(-100,100) for a in q])
  assert 0<broad.sum()<len(q)
  nb+=int(broad.sum());nl+=int((~broad).sum());wb+=int((bits[:,broad]==3).sum());wl+=int((bits[:,~broad]==3).sum())
 result['labels']=dict(n=n,broad=nb,local=nl,steps=steps,broad_success=wb,local_success=wl)
 return result
if __name__=='__main__':
 x=verify(read('roots.json'));save('scope.audit',x);print('SCOPE',x['all'],x['labels'])
