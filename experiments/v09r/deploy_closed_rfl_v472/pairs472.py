from env472 import *
from concurrent.futures import ProcessPoolExecutor
def trajectories(r,fit):
 c=ctx(r,m=0);v=prefix(c);opts=menu(v,inc(c)[0]);pick=(2,*W.EMPTY);facts=[];dis=[];confirm=[];steps=v['n']
 for m in (0,1):
  c=ctx(r,m=m);proof=prefix(c);assert proof['spatial']==v['spatial']
  rs=[roll(c,k,pick,sp=True) for k in (11,12)];facts.append([receipt(z) for z in rs]);steps+=sum(z['n'] for z in rs)
  d=[[brief(roll(c,k,q)) for q in opts] for k in range(31,35)];steps+=sum(z['n'] for a in d for z in a);dis.append(d)
 y=np.array([[[z['y'][2] for z in a] for a in m] for m in dis]).mean(1)
 # Pair chosen ONLY on the discovery tapes. Direction blinded by fixed, independent permutation.
 order=np.random.default_rng(seed(r,'handles')).permutation(len(opts)).tolist();pairs=[(a,b) for j,a in enumerate(order) for b in order[j+1:]]
 def val(ab):
  i,j=ab;x=y[:,i]-y[:,j];return min(abs(x)) if x[0]*x[1]<0 else -1
 a,b=max(pairs,key=val);key=dig([opts,a,b,dis])
 return dict(r=r,v=public(v),q=opts,x=[action(v,q) for q in opts],facts=facts,d=dis,pair=[a,b],key=key,confirm=confirm,steps=steps)
def job(arg):return trajectories(*arg)
def gather(tag,block,n):
 with ProcessPoolExecutor(max_workers=8) as ex:z=list(ex.map(job,[(r,tag=='fit') for r in roots(block,n)],chunksize=1))
 save(tag+'.json',z)
if __name__=='__main__':
 gather('fit',2420,160);gather('pairs',2430,192)

