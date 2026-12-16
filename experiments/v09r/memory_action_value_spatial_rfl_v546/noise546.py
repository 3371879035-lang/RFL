"""Cross-tape sampling variation; not a randomized training ablation."""
from audit546 import *
def analyze(out):
 stats={}
 for arm in 'rsdx':
  records=[]
  for f in sorted(out.glob('?'+arm+'?.data.npz')):
   with np.load(f) as z:
    v=z['mask'][:,:,0].copy();v[:,0]=False
    records.append(z['y'][v,13:22].reshape(-1,3,3))
  x=np.concatenate(records).astype(float)
  v=x.sum(1);d,c,u=v.sum(0)
  net=(2*x[:,:,2]-x[:,:,1])/4
  # variance of the three exchangeable four-tape measurements of a fixed candidate
  variance=float(net.var(1,ddof=1).mean())
  stats[arm]=dict(n=len(x),D=int(d),C=int(c),U=int(u),pd=d/(len(v)*12),pc=c/d,py=u/c,
   noC4=np.mean(x[:,:,1]==0),noC12=np.mean(v[:,1]==0),zero4_but_C12=np.mean((x[:,0,1]==0)&(v[:,1]>0)),
   sd4=variance**.5,sd12=(variance/3)**.5,corr4_8=np.corrcoef(net[:,0],net[:,1:].mean(1))[0,1],
   opposite_sign=int(np.sum(net[:,0]*net[:,1:].mean(1)<0)))
 return stats
with open('noise.json','x') as f:json.dump({s:analyze(Path(s)) for s in ('dev','formal') if Path(s).exists()},f,indent=2)
