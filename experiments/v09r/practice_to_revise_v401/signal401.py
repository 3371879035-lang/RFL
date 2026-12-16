"""Why may a useful experiment be misread? Practice-only scalar calibration, then a paired, untouched prospective-noise test. No change of controller."""
from pathlib import Path
import numpy as np,json,gzip,sys
P=Path(__file__).resolve().parent
def main():
 d=P/sys.argv[1];out=P/sys.argv[2];D={};test=[]
 for l in gzip.open(d/'cases.jsonl.gz','rt',encoding='utf8'):
  c=json.loads(l);q=int(c['q']);p=float(c['prior'][q]-c['prior'][5]);dy=float(c['probe'][0]);f=np.asarray(c['future'],float);y=f[:,q]-f[:,5];key=c['k'];e=dy-p
  if c['ph']=='practice':
   u=D.setdefault(key,np.zeros(3));u+=[e*e,e*(y.mean()-p),1]
  elif c['ph']=='blind':test.append((key,p,dy,y))
 G={}
 for k,u in D.items():
  alpha=u[1]/u[0] if u[0] else 0.;a=[z for z in test if z[0]==k];aa=np.array([z[1] for z in a]);bb=np.array([z[2] for z in a]);ff=np.stack([z[3] for z in a]);future=ff.mean(1)
  r=lambda p:float(np.mean((p[:,None]-ff)**2));cuts={}
  for name,mask in [('positive',bb>0),('zero',bb==0),('negative',bb<0)]:
   cuts[name]=dict(n=int(mask.sum()),avg_future=float(future[mask].mean()) if np.any(mask) else None,avg_prior=float(aa[mask].mean()) if np.any(mask) else None)
  xx=ff[:,:ff.shape[1]//2].mean(1);yy=ff[:,ff.shape[1]//2:].mean(1);cv=float(np.cov(xx,yy,bias=True)[0,1]);corr=float(np.corrcoef(xx,yy)[0,1]) if xx.std()>0 and yy.std()>0 else None
  G[k]=dict(practice_n=int(u[2]),alpha=float(alpha),blind_n=len(a),mse_prior=r(aa),mse_copy_current_trial=r(bb),mse_practice_weight=r(aa+alpha*(bb-aa)),observed=cuts,split_cov=cv,split_corr=corr,split_unequal=int((xx!=yy).sum()),outcome_varies_across_repeats=int((ff.min(1)!=ff.max(1)).sum()),both_signs=int(((ff.max(1)>0)&(ff.min(1)<0)).sum()))
 with out.open('x',encoding='utf8') as f:json.dump(G,f,ensure_ascii=False)
 print(G)
if __name__=='__main__':main()
