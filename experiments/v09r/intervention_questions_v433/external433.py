"""Post-freeze C423 check of 5/15/30min on IDENTICAL disjoint archive trials; C never selects a checkpoint."""
from learn433 import *
from collections import Counter
def dataset():
 d=loadgroup('C');g=np.random.default_rng(433177);samples=[]
 for n,r in enumerate(d['ids']):
  v=d['V'][n,...,0];available=np.flatnonzero((v==0).sum(0)>=2)
  if not len(available):continue
  q=int(g.choice(available));s,t=g.choice(np.flatnonzero(v[:,q]==0),size=2,replace=False);o=g.permutation(np.setdiff1d(np.arange(24),[s,t]));it=o[0];fu=o[1:17];p=d['Z'][n];x=feat(d['E'][n],d['goal'][n],q,p[s,0],p[s,1+q],p[t,0],p[t,1+q]);z=int(code(v[it,q],v[it,1-q]));m=d['M'][n,it];m=FLIP[m] if q else m
  future=v[fu][:,[q,1-q]];h=1-np.sign((future[:,0]-future[:,1]).reshape(2,8).sum(1));samples.append((int(r),x,z,m,future,h,int(g.integers(24))))
 return samples,len(d['ids'])
def run(net,ds):
 out={s:[] for s in ('choice','masked','random','ordinary')};reads=Counter()
 for r,x,z,m,y,h,jr in ds:
  p=net.plan(x,jr);hs={'masked':p['h0'][z]};acts={'masked':p['actions0'][z],'ordinary':int(np.argmax([0,GRID[z,0]/3,GRID[z,1]]))}
  for s,v in p['views'].items():
   j=v['j'];obs=m[j];hs[s]=v['h'][z][obs];acts[s]=v['actions'][z][obs];reads[j]+=int(s=='choice')
  for s,a in acts.items():
   ce=-np.log(np.maximum(1e-300,np.array(hs[s])[h])).mean() if s in hs else None
   val=float(y[:,a-1].mean()) if a else 0.;out[s].append((r,a,val,ce))
 ans={}
 for s,rs in out.items():
  ad=np.asarray([[v[1],v[2],np.nan if v[3] is None else v[3]] for v in rs]);ans[s]=dict(actions=np.bincount(ad[:,0].astype(int),minlength=3).tolist(),value=float(ad[:,1].mean()),nll=None if s=='ordinary' else float(ad[:,2].mean()))
 vs=np.asarray([x[2] for x in out['choice']])-np.asarray([x[2] for x in out['masked']]);ac=np.asarray([x[1] for x in out['choice']])!=np.asarray([x[1] for x in out['masked']]);return dict(arms=ans,change=[int(((vs>0)&ac).sum()),int(((vs<0)&ac).sum()),int(((vs==0)&ac).sum())],changed=int(ac.sum()),questions={str(k):int(v) for k,v in reads.items()})
if __name__=='__main__':
 f=read(HERE/'fit'/'done.json');d,n=dataset();fitids=np.load(HERE/'fit'/'training_ids.npz');assert not np.intersect1d(np.array([x[0] for x in d]),np.r_[fitids['train'],fitids['dev']]).size
 rows={}
 for v in f['checkpoints']:
  p=HERE/'fit'/v['file'];assert sha(p)==v['sha'];rows[str(v['limit'])]=run(Deploy(p),d)
 write(HERE/'external.json',dict(total_roots=n,eligible=len(d),oracle_labels='16 disjoint futures as 2x8',rows=rows,selected=f['selected']['limit'],seed=433177,code=sha(Path(__file__))))
