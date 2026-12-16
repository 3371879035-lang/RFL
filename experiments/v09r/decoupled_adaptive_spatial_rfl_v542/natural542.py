"""Disjoint, unselected deployment-like calibration roots. No training-screen examples."""
from train542 import *
from calstats542 import estimates
NAT=1536
def init(folder):
 global models
 models={a:[weights(Path(folder)/f'{j}{a}2.npz') for j in range(3)] for a in ARMS}
def case(job):
 base,i,a=job;r=root(base,15,i,True);w=models[a]
 c=W.context(r);o=W.incumbent(c)
 h,old,_,_=block(c,0,o,[],0,a,w)
 ctx=W.context(r,0,shifts(r,2,i)[1])
 h=(h+[packet(old,play(ctx,10000,old),1)])[-L:]
 Q,_=proposals(h);rec=[]
 if len(Q)<2:return r,a,rec
 p=predict(w,a,h,Q,1)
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
   g=(h+[packet(q,play(ctx,20000,q),1)])[-L:]
   q2=choose(w,a,g,proposals(g)[0],1,True)
   target=(benefit+sum(t['y'][2]-u['y'][2] for t,u in zip(count(q2),A)))/24
   raw=.5*(valueof(p,a)[j]+p[j,3]-p[0,0])
  rec.append((revision(p,j,h,final,a),[i,int(final),j,raw,target,d,c,benefit,*evidence(p,h),int(sum(u["y"][2] for u in A)<=3)]))
 return r,a,rec
def calibrate(out,base):
 featureset={a:[] for a in ARMS}
 with Pool(11,initializer=init,initargs=(str(out),)) as pool:
  jobs=[(base,i,a) for i in range(NAT) for a in ARMS]
  for k,(r,a,rec) in enumerate(pool.map(case,jobs,chunksize=3)):
   assert r==root(base,15,k//4,True)
   featureset[a].extend(rec)
   if (k+1)%1536==0:stamp('natural', (k+1)//4)
 results={}
 for a in ARMS:
  X,Y=map(np.array,zip(*featureset[a]))
  fit,pred=estimates(X,Y)
  results[a]=fit
  np.savez_compressed(out/f'cal{a}.npz',rows=Y,X=X,pred=pred)
 put(out/'calibration.json',results)
