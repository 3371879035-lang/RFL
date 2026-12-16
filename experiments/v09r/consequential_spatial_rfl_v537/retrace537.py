import sys,json,gzip
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
old=Path(__file__).resolve().parent.parent/'condition_anchored_spatial_rfl_v536'
sys.dont_write_bytecode=True
sys.path.insert(0,str(old))
import world536 as W
def pair_features(a,b):
 u,v=a['spatial'],b['spatial'];n=min(len(u),len(v))
 diff=np.flatnonzero(u[:n,4]!=v[:n,4])
 if not len(diff):
  assert a['actions']==b['actions'] and a['y']==b['y']
  return None
 t=int(diff[0]);p=u[t:n,2:4];q=v[t:n,2:4];dist=abs(p-q).max(1)
 near=dist<=1
 together=near[:-2]&near[1:-1]&near[2:]
 # Three consecutive close frames AFTER the initial four-step commitment.
 meet=np.flatnonzero(together[4:])+4
 def danger(x):
  d=np.minimum(x[t:,22],11)
  return [int((d<=3).any()),int(d.min()),int((d<=6).sum())]
 def peak(x):
  return x[t:min(n,t+32),22]
 days=peak(v);last=peak(u)
 return [t,n-t,int(len(meet)>0 and meet[0]<16),int(len(meet)>0),int((dist[4:16]>=5).any()),int(dist.max()),int(a['n']),int(b['n']),*danger(u),*danger(v),int(last.min()<=6),int(days.min()<=6),int(a['y'][2]),int(b['y'][2]),int(not dist.any())]
def run(job):
 a,y=job;r=a['r'];c=W.context(r,0,1);rows=[]
 for j in range(16):
  oldp,newp=[W.roll(c,1000200+j,tuple(p),receipt=True) for p in (a['old'],a['changed'][0])]
  assert oldp['y']==y['old'][j] and newp['y']==y['changed'][j]
  f=pair_features(oldp,newp);assert bool(f)==bool(y['D'][j])
  if f:rows.append([r,j,*f])
 return rows
def read(f):
 with gzip.open(old/'dev'/f,'rt') as g:
  for l in g:yield json.loads(l)
if __name__=='__main__':
 jobs=[(a,y) for a,y in zip(read('commit1.gz'),read('grade1.gz'),strict=True) if a['old']!=a['changed'][0] and all(sum(x)>=4 and sum(z)<=2 for x,z in y['evidence'])]
 with ProcessPoolExecutor(10) as p:data=sum(p.map(run,jobs),[])
 assert len(jobs)==150 and len(data)==2219
 x=np.array(data)[:,2:];z=x[x[:,16]==x[:,17]]
 assert len(z)==2155
 def summarize(z):
  delta=z[:,7]-z[:,6]
  return dict(n=len(z),rejoin16=int(z[:,2].sum()),rejoinEver=int(z[:,3].sum()),reach5=int(z[:,4].sum()),samePos=int(z[:,18].sum()),bothClose=int((z[:,8]*z[:,11]).sum()),bothThreat32=int((z[:,14]*z[:,15]).sum()),longer=int((delta>0).sum()),shorter=int((delta<0).sum()),meanSteps=float(delta.mean()),medianAbsolute=float(np.median(abs(delta))),eligible16=int((z[:,1]>=18).sum()),far16=int(((z[:,1]>=18)&(z[:,2]==0)).sum()))
 info={'unchanged':summarize(z),'both_failed':summarize(z[z[:,16]==0]),'flip':summarize(x[x[:,16]!=x[:,17]])}
 print(info)
 with open('retrace.json','x') as f:json.dump(dict(summary=info,rows=data),f)
