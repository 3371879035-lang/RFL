from learner441 import *
KGRID=(1.,4.,16.,64.)
def score_one(k):
 L=Library()
 with np.load(W/'fit'/'dev.npz') as f:ds=dict(f)
 roots=[];scores=[];logs=[]
 for rt,x,z,p in zip(ds['root'],ds['x'],ds['z'],ds['cost']):
  task=L.task(x);fresh=Expert(task,k);src=[];lik=[]
  for side in range(2):
   for rep in range(2):
    b=rep*7;old=fresh
    for j,q in enumerate(SOURCE):old=old.updated(q,int(z[side,b+j,q]))
    v=single(old).nominate(0,0,False);q=fullq(0,v);old=old.updated(q,int(z[side,b+6,q]));inc=v if single(old).gain(0,v)>0 else 0
    # Public future receipts from this same visit, no acquisition by the field model.
    cq=fullq(inc,next(v for v in ((rep+1)%4,(rep+2)%4,(rep+3)%4,(rep+4)%4) if v!=inc))
    test=(COMMON,(rep+side+1)%4,cq);source_loss=0.;base=old
    for n,q1 in enumerate(test):
     zz=int(z[side,16+3*rep+n,q1]);source_loss-=np.log(base.m[q1,zz]);base=base.updated(q1,zz)
    src.append(source_loss/3)
    for other in range(2):
     eo,ef=old,fresh;lo=lf=0.
     # Selector never receives the indices of either continuous visit; use both empirical revisit streams for out-of-root prediction calibration.
     for n,q1 in enumerate(test):
      zz=int(z[other,24+3*rep+n,q1]);lo+=np.log(eo.m[q1,zz]);lf+=np.log(ef.m[q1,zz]);eo=eo.updated(q1,zz);ef=ef.updated(q1,zz)
     lik.append([lo,lf])
  roots.append(rt);scores.append(np.mean(src));logs.append(lik)
 roots=np.asarray(roots);uid,iv,ct=np.unique(roots,return_inverse=True,return_counts=True);wt=1/ct[iv];wt/=wt.sum();ss=float(wt@np.array(scores));out=W/'fit'/f'k{int(k)}.npz';assert not out.exists();np.savez(out,root=roots,ll=np.array(logs),w=wt,source=np.asarray(scores));return dict(k=k,source_nll=ss,roots=len(uid),receipts=int(len(roots)*24),sha=dig(out))
def main():
 start=time.time();wr(W/'fit'/'fit_start.json',dict(utc=start,bank=dig(W/'fit'/'bank.json'),code=dig(Path(__file__)),theory=dig(W/'MODEL.md'),protocol=dig(W/'PROTOCOL.md'),model=dig(W/'learner441.py'),grid=KGRID,prior='uniform on initial trust; midpoint integration; each task root gets weight 1 in log marginal'))
 with ProcessPoolExecutor(4) as pp:res=list(pp.map(score_one,KGRID))
 best=min(res,key=lambda v:v['source_nll']);k=best['k'];rho=(np.arange(401)+.5)/401
 with np.load(W/'fit'/f'k{int(k)}.npz') as f:l=f['ll'];w=f['w'];M=len(set(f['root']))
 xx=np.logaddexp(np.log(rho)[:,None,None]+l[None,:,:,0],np.log1p(-rho)[:,None,None]+l[None,:,:,1]);loglike=M*(xx.mean(2)@w);prob=np.exp(loglike-loglike.max());prob/=prob.sum();avg=float(prob@rho);lim=rho[np.searchsorted(prob.cumsum(),[.025,.975])]
 rec=dict(utc=time.time(),k=k,rho=avg,trust_posterior_central=lim.tolist(),grid=res,source=dig(Path(__file__)),bank=rd(W/'fit'/'bank.json'),fit_seconds=time.time()-start);wr(W/'fit'/'lock.json',rec);print(enc([k,avg,lim.tolist(),res]),flush=True)
if __name__=='__main__':main()

