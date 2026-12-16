"""Train-only descriptive diagnostic, not a replacement actor. No field evidence is used for fitting."""
from env435 import HOME,rd,wr,digest
import numpy as np
from pathlib import Path
def prior_table():
 with np.load(HOME/'fit'/'ids.npz') as a:keep=set(a['train'].tolist())
 seen=set();tab=np.zeros((4,4,9,12),int);div=np.zeros(4,int);ns=0;occ=0
 for i in range(8):
  with np.load(HOME/'experience'/f'part_{i}.npz') as ar:
   for rt,zz,cc in zip(ar['ids'],ar['z'].astype(int),ar['c']):
    if rt not in keep or rt in seen:continue
    seen.add(rt);ns+=1;zz=zz.reshape(3,8,4);cc=cc.reshape(3,8,3);effect=(zz//12!=4).any(1).reshape(3,2,2)@np.array([1,2]);div+=np.bincount(effect.ravel(),minlength=4);occ+=int(np.all(cc[:,:,2]==4) and np.any(cc[:,:,:2]!=4))
    for b in range(3):
     for d in range(4):
      y,m=np.divmod(zz[(b+1)%3,:,d],12);np.add.at(tab[d,effect[b,d//2]],(y,m),1)
 assert seen==keep
 from learn435 import mask
 ok=mask();cnt=tab.sum(1);base=(cnt+.5*ok);den=base.sum(-1,keepdims=True);base=np.divide(base,den,out=np.zeros_like(base),where=den>0)
 cond=(tab+base[:,None])/(tab.sum(-1,keepdims=True)+1);p=HOME/'historical_frequency.npz';assert not p.exists()
 np.savez_compressed(p,counts=tab,conditional=cond,baseline=base);wr(HOME/'historical_frequency.json',dict(train_only=True,roots=ns,blocks=div.tolist(),original_and_full_same_all_24_but_single_effect=occ,sha=digest(p),method='3 rotations of disjoint 8-tape blocks, Jeffreys marginal, one marginal record of shrinkage per cell, not used to pick any policy'))
if __name__=='__main__':prior_table()

