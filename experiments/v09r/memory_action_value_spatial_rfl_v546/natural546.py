"""Disjoint, unselected deployment-like calibration roots. No training-screen examples."""
from train546 import *
from calstats546 import estimates
NAT=1536
SAME=4096
def location(base,i):
 return root(base,15,i,True) if i<NAT else root(base,16,i-NAT,True)
def init(folder):
 global models,ranks
 ranks=rd(Path(folder)/'rank.json')
 models={a:[weights(Path(folder)/f'{j}{a}2.npz') for j in range(3)] for a in ARMS}
def case(job):
 base,i,a=job;r=location(base,i);w=models[a]
 c=W.context(r);o=W.incumbent(c)
 if i<NAT:
  h,old,_,_=block(c,0,o,[],0,a,w)
  ctx=W.context(r,0,shifts(r,2,i)[1])
  h=(h+[packet(old,play(ctx,10000,old),1)])[-L:];blocknum=1
 else:
  ctx=c;blocknum=0
  H=[packet(o,play(c,0,o),0)]
  pool,_=proposals(H)
  x,l=inputs(H,pool,a,0)
  u=np.mean([net(z,x,l)[:,3] for z in w],axis=0)
  old=pool[1+int(u[1:].argmax())] if len(pool)>1 else o
  h=H+[packet(old,play(ctx,1,old),0)]
 Q,_=proposals(h);rec=[]
 available=int(len(Q)>1)
 if not available:Q=[old,old]
 p=enhanced(w,a,h,Q,blocknum,{'rank':ranks[a]})
 memo={}
 def count(q):
  memo[q]=[W.roll(ctx,30000+t,q) for t in range(12)]
  return memo[q]
 A=count(old)
 for final in (False,True):
  j=int(nomination(p,final,a));q=Q[j]
  v=count(q)
  benefit=sum(t['y'][2]-u['y'][2] for t,u in zip(v,A))
  d=sum(t['actions']!=u['actions'] for t,u in zip(v,A))
  c=sum(t['y'][2]!=u['y'][2] for t,u in zip(v,A))
  assert c<=d
  if final:target=benefit/12;raw=valueof(p,a)[j]
  else:
   g=(h+[packet(q,play(ctx,20000,q),blocknum)])[-L:]
   q2=choose(w,a,g,proposals(g)[0],blocknum,True)
   target=(benefit+sum(t['y'][2]-u['y'][2] for t,u in zip(count(q2),A)))/24
   raw=.5*(valueof(p,a)[j]+p[j,3]-p[0,0])
  xx,raw,op,key=typed(p,j,h,Q,final,a)
  group=['local','first','verified','other'].index(key[:-1])
  rec.append((xx,[i,int(final),j,raw,target,d,c,benefit,*evidence(p,h),int(sum(u["y"][2] for u in A)<=3),group,op,available]))
 return r,a,rec
def calibrate(out,base):
 featureset={a:[] for a in ARMS}
 with Pool(11,initializer=init,initargs=(str(out),)) as pool:
  jobs=[(base,i,a) for i in range(NAT+SAME) for a in ARMS]
  for k,(r,a,rec) in enumerate(pool.map(case,jobs,chunksize=3)):
   assert r==location(base,k//4)
   featureset[a].extend(rec)
   if (k+1)%1536==0:stamp('natural', (k+1)//4)
 results={}
 for a in ARMS:
  X,Y=map(np.array,zip(*featureset[a]))
  fit,pred=estimates(X,Y,a,rd("recipe.json")["bits"][0]=="1")
  results[a]=fit
  np.savez_compressed(out/f'cal{a}.npz',rows=Y,X=X,pred=pred)
 put(out/'calibration.json',results)
