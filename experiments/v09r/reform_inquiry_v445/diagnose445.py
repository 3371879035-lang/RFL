"""After locked field: did independent whole trials only discard good changes? No refits or new episodes."""
from fit445 import readphase
from policy445 import *
def main():
 d=readphase('blind',('rt','y','inc','first','mem','field','levels','sz','vt','question','hJ','hL','rules','valid','cp'))
 rt=d['rt'];r,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);rng=np.random.default_rng(4458301);idx=rng.integers(len(r),size=(3000,len(r)));n=len(rt);a=np.arange(n)[:,None];b=np.arange(2)[None,:];y=d['y'].mean(2);ha=[d['y'][:,:,k::2].mean(2) for k in (0,1)]
 def stat(v):cs=np.bincount(iv,weights=v.mean(1)/ct[iv]);return [float(cs.mean()),*np.quantile(cs[idx].mean(1),[.025,.975]).tolist()]
 field=d['field'];st=d['mem'][...,0];F=field[...,6,:];O=field[...,2,:];M=field[...,8,:];va=d['valid'];future=lambda j,m=y:m[a,b,j]
 out={'context':'post-field descriptive readback, identical paid routes; no intervention rerun or selection from this table'}
 for j in (0,1,6,7):
  f=field[...,j,:];g=future(f[...,0]);cand=future(f[...,2]);pre=future(f[...,3]);v=va & (d['levels'][...,j]>0);rets={}
  for nm,act in [('nominee',f[...,2]),('signed_pre_decision',f[...,3])]:
   delta=g-future(act);flip=v&(act!=f[...,0]);rr0=np.where(v,delta,0)
   ret=dict(changes=int(flip.sum()),cases_better_flat_worse=[int((flip & z).sum()) for z in (delta>0,delta==0,delta<0)],per1000_all_enrolled=stat(rr0*1000));rets[nm]=ret
  out[ARMS[j]]=rets
 paid=(d['levels'][...,0]==2);A=field[...,0,:];dif=paid&(A[...,0]!=M[...,0]);dm=future(A[...,0])-future(M[...,0]);ex={}
 for k,sel in [('paid_read_different',dif),('paid_read_better',dif&(dm>0)),('paid_read_worse',dif&(dm<0)),('paid_read_equal',dif&(dm==0))]:
  wh=np.argwhere(sel)
  if len(wh):
   i,b0=wh[0];z=d['question'][i,b0,0];ex[k]=dict(row=int(i),branch=int(b0),root=int(rt[i]),first=d['first'][i,b0],memory=d['mem'][i,b0],rules=d['rules'][i],old_descriptor=list(descriptor(int(d['question'][i,b0,1,0]),d['rules'][i])),new_descriptor=list(descriptor(int(z[0]),d['rules'][i])),alternatives=z[1:],two_prior_forecasts=d['hJ'][i,b0,0],observed=d['sz'][i,b0,0],signed_nominations=d['vt'][i,b0,0],actual=A[i,b0],same_paid_mask=M[i,b0],ordinary=O[i,b0],means=y[i,b0],split_means=[h[i,b0] for h in ha])
 out['main_bought_two_vs_same_ignoring_receipt']=dict(bought_two=int(paid.sum()),different_final=int(dif.sum()),better_flat_worse=[int((dif&v).sum()) for v in (dm>0,dm==0,dm<0)],examples=ex)
 wr(W/'diagnosis.json',out);print(enc({k:v for k,v in out.items() if k not in ('main_bought_two_vs_same_ignoring_receipt','context')}))
if __name__=='__main__':main()

