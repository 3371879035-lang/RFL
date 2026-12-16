"""Explanatory analysis ONLY AFTER checkpoint/secondary lock. Uses only former history, no new field cases or training/tuning."""
from value440 import *
def half(i):
 lib=Library();records=[];seen=set()
 for n in ('old','calread','prevtrain','prevtest','fresh','lastfield'):
  f=(W/'history' if n=='lastfield' else OLD/'library')/f'{n}_{i}.npz'
  with np.load(f) as ff:a=dict(ff)
  for t,rt in enumerate(a['id']):
   rt=int(rt)
   if (n!='lastfield' and bucket(rt)<8) or not dev(rt) or rt in seen:continue
   seen.add(rt);y=int(a['y'][t,0]);v=int(a['v'][t]);r=a['r'][t,0];p=Plan(lib.mixture(lib.prep(a['x'][t]),r),int(a['c'][t,0]),v,y);z=a['z'][t];c=a['p'][t]
   one=Pairs(z[::2],c[::2]).labels(p);two=Pairs(z[1::2],c[1::2]).labels(p);records.append((rt,one,two))
 return records
def main():
 assert (W/'fit'/'calibration.json').exists()
 with ProcessPoolExecutor(4) as pool:parts=list(pool.map(half,range(8)))
 rows={};[(rows.setdefault(i,(u,v))) for part in parts for i,u,v in part]
 assert len(rows)==rd(W/'pairs'/'done.json')['dev_roots'];N=len(rows);A,B0=np.asarray(list(rows.values())).transpose(1,0,2,3);rg=np.random.default_rng(44020719);bs=rg.integers(N,size=(1800,N));out={}
 def corr(x,y):
  a=x-x.mean(-2,keepdims=True);b=y-y.mean(-2,keepdims=True);return (a*b).mean((-1,-2))/np.sqrt((a*a).mean((-1,-2))*(b*b).mean((-1,-2)))
 for label,j in [('prob_final_switch',0),('signed_later_availability',3),('extra_steps_normalized',4),('independent_net',5),('signed_budget_gain',6)]:
  x,y=A[:,:,j],B0[:,:,j];v=[corr(x[part],y[part]) for part in np.array_split(bs,45)];ci=np.quantile(np.concatenate(v),[.025,.975]);test=(abs(x)>1e-10)&(abs(y)>1e-10)
  out[label]=dict(correlation_across_roots_after_removing_each_question_mean=[float(corr(x,y)),*map(float,ci)],both_halves_nonzero=int(test.sum()),same_sign_given_both_nonzero=float((x[test]*y[test]>0).mean()) if test.any() else None)
 x=np.c_[np.zeros(N),A[:,:,-1]];y=np.c_[np.zeros(N),B0[:,:,-1]];ib=x.argmax(1);jb=y.argmax(1);k=np.arange(N);src=(x[k,ib]+y[k,jb])/2;other=(y[k,ib]+x[k,jb])/2
 ans=dict(utc=time.time(),historical_dev_roots=N,native_calls=0,selector_already_locked=dig(W/'fit'/'calibration.json'),same_first_public_receipt=0,split='even versus odd of 40 distinct downstream history tapes; 20 each; first encountered case per dev root and first practice receipt index 0',times_per_half=20,results=out,optimistic_best_of_half=dict(own=float(src.mean()),other=float(other.mean()),other_ci=np.quantile(other[bs].mean(1),[.025,.975]).tolist(),nonzero_choices=int((ib!=0).sum()+(jb!=0).sum())),code=dig(Path(__file__)));wr(W/'history_stability.json',ans);print(enc(ans['results']),flush=True)
if __name__=='__main__':main()

