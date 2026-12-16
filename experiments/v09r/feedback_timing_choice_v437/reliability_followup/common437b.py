from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;sys.path.insert(0,str(BASE))
from world437 import *
from actor437 import Bank,EYE,U,mode,norm,mem
from field437 import frozen,bare
from live437 import pair,later
GRID=(0.,.25,.5,.75,1.);NAMES=('old','read_only','read_and_choose','masked','ordinary')
def transform(w,L,alpha,beta):
 # Proper channel. The only nontrivial conditional is the split of both-live (raw 3,4,5).
 C=np.concatenate((L[:,:,:3],L[:,:,3:6].sum(-1,keepdims=True)),axis=-1)
 Cnew=alpha*C+(1-alpha)*np.einsum('i,qic->qc',w,C)[:,None,:]
 fine=np.divide(L[:,:,3:6],C[:,:,3,None],out=np.zeros_like(L[:,:,3:6]),where=C[:,:,3,None]>0)
 wc=w[None,:]*Cnew[:,:,3];wc=np.divide(wc,wc.sum(1,keepdims=True),out=np.zeros_like(wc),where=wc.sum(1,keepdims=True)>0);fbase=np.einsum('qi,qij->qj',wc,fine)
 fine=beta*fine+(1-beta)*fbase[:,None,:]
 return np.concatenate((Cnew[:,:,:3],Cnew[:,:,3,None]*fine),axis=-1)
def set_reliability(s,alpha,beta):
 s.L[:WAIT,:,:6]=transform(s.w,s.L[:WAIT,:,:6],alpha,beta);return s
def calibrate():
 b,k=frozen();ix=mem('cal');xx=mem('all_x');ne=mem('neighbors');mm=mem('all_m');zw=mem('all_wait');br=mem('all_branch');rg=np.random.default_rng(43798453);vpred=[];cases=0;used=0;raw=0.;err=0.
 for i in ix:
  perm=rg.permutation(32);s=b.scene(xx[i],k,ne[i]);d,_=s.initial();ys=EFFECT[br[i,perm[4:],2:]];hist=np.eye(3)[ys].mean(0);pro=[];cache={}
  for tape in perm[:4]:
   m=int(mm[i,tape,d])
   if not m%5:continue
   if m not in cache:
    s.first(d,m);sc=s.score();q=s.best(sc,'ratio',np.arange(Q)<WAIT);cache[m]=(q,s.w.copy(),s.L[q,:,:6].copy())
   q,w,L=cache[m];z=int(zw[i,tape,d,q]);C=s.C@EYE
   p0=norm(w*L[:,z])@C.reshape(len(w),-1);ls=np.empty((5,5))
   for ia,al in enumerate(GRID):
    for ib,be in enumerate(GRID):
     l=transform(w,L[None,:,:],al,be)[0];err=max(err,float(abs(l.sum(1)-1).max()))
     pp=(norm(w*l[:,z])@C.reshape(len(w),-1)).reshape(3,3);ls[ia,ib]=-(hist*np.log(np.maximum(pp,1e-18))).sum(1).mean()
     if al==be==1:assert np.allclose(p0,pp.ravel(),atol=1e-11)
   pro.append(ls);used+=1
  if pro:vpred.append(np.mean(pro,axis=0));cases+=1
 val=np.mean(vpred,axis=0);ii,jj=min(np.ndindex(val.shape),key=lambda idx:(val[idx],(1-GRID[idx[0]])**2+(1-GRID[idx[1]])**2))
 wr(HERE/'strength.json',dict(alpha=GRID[ii],beta=GRID[jj],grid=GRID,loss=val.tolist(),eligible_calibration_roots=cases,total_roots=len(ix),samples=used,normalization_error=err,prior_models=dig(BASE/'fit'/'trained.json'),contract=dig(HERE/'PROTOCOL.md'),source=dig(Path(__file__))))
if __name__=='__main__':calibrate()

