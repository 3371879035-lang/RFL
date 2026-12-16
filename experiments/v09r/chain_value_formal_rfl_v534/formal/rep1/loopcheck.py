"""Independently reconstruct fixed menus, ridge coefficients, revisions and value targets."""
from audit534 import *
from verifyA import verify_episode
def review(pool,labels):
 start=check('L.seal');opening=read('L.open')
 assert start<=opening['time']<check('S.seal') and opening['seal']==sha('L.seal')
 h=raw('L.plan');b=raw('L.fit');W,U,P=raw('L.decisions');g=raw('L.final');targ=raw('L.data')
 ix=[];X=[];t=[];base=[];fin=[];seen=[]
 rows=[(z,y) for z,y in zip(pool,labels,strict=True) if 'Q' in z]
 for i,((z,y),v,(bits,_),(chains,_),(ids,target)) in enumerate(zip(rows,h,b,g,targ,strict=True)):
  assert v['r']==z['r'] and ids==v['ids']
  ix.append(z['r']%4)
  J=np.argsort(-v['prior'],kind='stable')[:,:2].T.flatten().tolist()
  assert ids==list(dict.fromkeys(J+np.random.default_rng(z['r']).permutation(len(z['Q'])).tolist()))[:8]
  assert bits.shape==(32,3,8,16) and chains.shape==(32,3,8,1) and max(bits.max(),chains.max())<=3
  assert np.array_equal(target,(chains[:,:,:,0]==3).mean(0))
  direct=y[0][:,ids];base.append(direct==3);fin.append(chains[:,:,:,0]==3)
  seen.append([u['bit'] for u in v['v']])
  p=1/(1+np.exp(-np.clip(v['logits'].astype(float),-30,30)))
  xx=np.empty((3,8,15,14))
  for j,a in enumerate(ids):
   verify_episode(v['v'][j],z['Q'][a]);ax=v['v'][j]['bit']
   for arm in range(3):
    q=v['Q'][arm][j]
    assert q[:2]==[z['Q'][a],()] and all(q[l+1]==q[0]+q[l] for l in range(2,16,2))
    if P[i,arm,j]==0:assert np.array_equal(direct[:,j],chains[:,arm,j,0])
    s=p[arm,j]
    x=s[1:][:,[5,6,6+ax,9-ax,ax-1,2-ax,2] if ax in (1,2) else [5,6,7,8,0,1,2]]
    xx[arm,j,:,:7]=x-x.mean(0)
    xx[arm,j,:,7:]=(s[1:].mean(0)-s[0])[[5,6,7,8,0,1,2]]
  X.append(xx);a=(bits==3).mean(0);t.append(a[:,:,1:]-a[:,:,:1])
 X=np.stack(X);t=np.stack(t);ix=np.array(ix)
 for k in range(4):
  for a in range(3):
   R=X[ix!=k,a].reshape(-1,14);d=t[ix!=k,a].ravel()
   sig=R.std(0);sig[sig==0]=1
   Z=(R-R.mean(0))/sig
   w=np.linalg.lstsq(np.vstack((Z,np.eye(14)*np.sqrt(.05*len(Z)))),np.r_[d-d.mean(),np.zeros(14)],rcond=None)[0]/sig
   b0=d.mean()-R.mean(0)@w
   assert np.allclose(np.r_[b0,w],W[k,a],atol=1e-7)
   assert np.allclose(X[ix==k,a]@w+b0,U[ix==k,a],atol=1e-7)
 assert np.array_equal(P,np.concatenate((U[:,:,:,:1]*0,U),-1).argmax(-1))
 x=np.array(base,dtype=int);y=np.array(fin,dtype=int)
 out=dict(roots=len(h),folds=np.bincount(ix),feedback=np.bincount(np.ravel(seen)),menu=8,arms={})
 i,j=np.triu_indices(8,1)
 def dif(a):return a[:,i]-a[:,j]
 for a,key in enumerate('rsd'):
  A=x.sum(1);F=y[:,:,a].sum(1)
  inv=dif(A)*dif(F)<0
  fa=dif(x[:,:16].sum(1));fb=dif(x[:,16:].sum(1))
  ga=dif(y[:,:16,a].sum(1));gb=dif(y[:,16:,a].sum(1))
  out['arms'][key]=dict(revisions=int((P[:,a]>0).sum()),direct=A.sum(),chain=F.sum(),
   rescues=int((~x.astype(bool)&y[:,:,a].astype(bool)).sum()),breaks=int((x.astype(bool)&~y[:,:,a].astype(bool)).sum()),
   pairs=inv.size,strict_reverse=inv.sum(),both_halves=((fa*ga<0)&(fb*gb<0)&(fa*fb>0)).sum(),
   top_changes=(A.argmax(1)!=F.argmax(1)).sum(),regret=(F.max(1)-F[np.arange(len(F)),A.argmax(1)]).sum())
 return out
