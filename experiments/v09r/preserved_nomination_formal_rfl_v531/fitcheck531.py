"""Independently rebuild four-fold scores using only frozen training logs."""
from stats528 import *
def ridge(x,y):
 u=x.mean(0);v=x.std(0);v[v==0]=1
 d=(x-u)/v
 b=np.linalg.solve(d.T@d/len(x)+.05*np.eye(d.shape[1]),d.T@(y-y.mean())/len(y))/v
 return np.r_[y.mean()-u@b,b]
def reduce_source(base,tag):
 rows={a:[] for a in 'rsd'}
 for g,v in zip(raw(base/(tag+'.plan')),raw(base/(tag+'.grade')),strict=True):
  q,t,_=v;arm=g['arm'];s=g['arms'][arm];ax=g['v']['bit']
  assert q==s['q'] and len(q)==16 and ax in (1,2) and t.shape==(32,16)
  p=1/(1+np.exp(-np.clip(s['out'].astype(float),-30,30)))
  rows[arm].append((g['r'],ax,(t==3).sum(0),p,[len(x) for x in q],s['features'],s['j']))
 return rows
def arrange(rows):
 ids,ax,y,p,l,feat,js=map(np.asarray,zip(*rows))
 u=np.stack([e[1:][:,[5,6,6+i,9-i,i-1,2-i,2]] for e,i in zip(p,ax)])
 return ids,ax,y,p,l,feat,js,u-u.mean(1,keepdims=True)
def recalc(data,weights,cv):
 ids,axis,y,p,l,feat,js,u=data
 g=p[:,1:,5]-p[:,1:,6]+(u*(weights[ids%4] if cv else np.tile(weights.mean(0),(len(ids),1)))[:,None,:]).sum(2)
 j=g.argmax(1)+1;i=np.arange(len(ids));hand=p[i,j];s=l[i,j]
 z=np.c_[hand[:,5:9],g.max(1)-np.sort(g,axis=1)[:,-2],hand[:,2]-p[:,0,2],p[:,0,2],hand[:,2],hand[:,:2],p[:,0,:2],axis==1,s==0,s==2,(j//2)/7,g.std(1),hand[i,6+axis]]
 r=np.c_[z,s==1,*[hand[:,7:9]*(s==a)[:,None] for a in (2,1,0)]]
 return j,z,r,y[i,j]-y[:,0]
def checkfits():
 base=Path('../code2_resolve_formal_rfl_v530/dev')
 src=reduce_source(base,'post');test=reduce_source(base,'trial')
 coef=dict(np.load('matched531.npz'));old=dict(np.load('active/post.npz'))
 res={};report=read('fit531.json')
 for a in 'rsd':
  s=arrange(src[a]);v=arrange(test[a])
  assert not set(s[0])&set(v[0]) and len(set(s[0]))==len(s[0])==2672 and len(set(v[0]))==len(v[0])==652
  ids,axis,y,p,l,feat,js,u=s
  delta=y[:,1:]/32-(p[:,1:,5]-p[:,1:,6])
  d=delta-delta.mean(1,keepdims=True)
  rank=np.stack([ridge(u[ids%4!=i].reshape(-1,7),d[ids%4!=i].flatten())[1:] for i in range(4)])
  np.testing.assert_allclose(rank,coef[a+'rank'],atol=1e-10)
  j,z,t,r=recalc(s,rank,True)
  J,Z,T,R=recalc(v,rank,False)
  w=np.zeros((4,19));w[:,1]=1;w[:,2]=-1
  def ev(w):
   X=Z if w.shape[1]==19 else T
   pred=(X@w[:,1:].T+w[:,0]).mean(1)>0
   return dict(accept=int(pred.sum()),net=int(R[pred].sum()),rejected=int(R[~pred].sum()))
  best=ev(w)['net'];method='raw';assert ev(w)==report[a][method]
  for k,h in [('calibrated',z),('typed',t)]:
   c=np.array([ridge(h[ids%4!=i],r[ids%4!=i]/32) for i in range(4)])
   b=ev(c);assert b==report[a][k]
   if b['accept']<len(J) and b['rejected']<=0 and (b['net']>best or (b['net']==best and method=='raw')):
    w=c;method=k;best=b['net']
  assert method==report[a]['winner'];np.testing.assert_allclose(coef[a],w,atol=1e-10)
  oldj,F,E,D=recalc(v,rank*0,False)
  assert np.array_equal(oldj,v[6]) and np.allclose(F,v[5])
  active=old[a];x=F if active.shape[1]==19 else E
  use=(x@active[:,1:].T+active[:,0]).mean(1)>0
  res[a]=dict(changes=(J!=oldj).sum(),oldDirect=D.sum(),newDirect=R.sum(),oldFinal=D[use].sum(),newFinal=best)
 save('fitcheck.json',res)
 print(res)
if __name__=='__main__':checkfits()
