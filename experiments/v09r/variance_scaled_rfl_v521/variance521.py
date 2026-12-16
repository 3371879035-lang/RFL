"""Crossed moment estimates using three training replicates; E3 is not a fourth replicate."""
from audit521 import *
from verifyA import compare
def crossed(X,scaling='direct',rawmeans=None):
 X=np.asarray(X,float);valid=np.isfinite(X).all(0);X=X[:,valid]
 R=X[:3];n=R.shape[1];assert n>=2
 a=R.mean(1);b=R.mean(0);g=R.mean()
 msr=n*a.var(ddof=1);msc=3*b.var(ddof=1)
 noise=((R-a[:,None]-b[None,:]+g)**2).sum()/(2*(n-1))
 train=(msr-noise)/n;root=(msc-noise)/3
 return dict(n=n,method=scaling,policy_means=X.mean(1) if rawmeans is None else rawmeans,
   MS_row=msr,MS_column=msc,MS_residual=noise,train=train,eval_root=root,interaction_plus_noise=noise,
   eval_panel=(root+noise)/n,one_run_mean_variance=train+(root+noise)/n,
   trio_average_variance=train/3+root/n+noise/(3*n),observed_replica_sd=a.std(ddof=1),
   ensemble_minus_mean=ci(X[3]-R.mean(0)) if rawmeans is None else None)
def vectors(t):
 x={};p=raw('V.transfer');y=raw('V.grade')
 g=[compare(h,v)['scores'] for h,v in zip(p,y,strict=True)]
 for k in ['Pre','Summary','Mismatch','StrongFull']:
  x['transfer_'+k]=[(s['Full']['top']-s[k]['top'])/24 if k in s else np.nan for s in g]
  x['error_'+k]=[s[k]['relative']-s['Full']['relative'] if k in s else np.nan for s in g]
 x['loss']=[sum(b['loss'] for b in s['blocks'])-sum(b['loss'] for b in a['blocks']) for a,s in raw('V.plan')]
 c=t['coverage'];z=c['end2end']['details'];loc={a['root']:a for a in c['details']}
 x['dual_root']=[j['root'] for j in z]
 for k in 'sd':
  for a in ['A','F']:x['chain_'+k+'_'+a]=[(j['r'][a]-j[k][a])/32 for j in z]
 hit={v['root']:bool(v['hit_ids']) for v in loc.values()}
 x['strict']=[int(hit.get(h['r'],False)) for h in raw('V.cover')]
 for k in ['hold','summary','ordinary']:
  d={r:(a['wins'][1]-dict(hold=a['AO'][0],summary=a['swins'],ordinary=a['ordinaryY'])[k])/32 for r,a in loc.items()}
  x['local_'+k]=[d.get(row['root'],np.nan) for row in z]
 return x
def variance(vec):
 assert all(x['dual_root']==vec[0]['dual_root'] for x in vec)
 out={}
 for k in vec[0]:
  if k=='dual_root':continue
  X=np.array([d[k] for d in vec])
  if k.startswith('local_'):
   mu=np.nanmean(X,axis=1,keepdims=True)
   I=np.isfinite(X);Z=mu+np.where(I,X-mu,0)/I.mean(1,keepdims=True)
   out[k]=crossed(Z,'ratio influence over common entry failures',mu.ravel())
   out[k]['conditional_n']=I.sum(1)
   if I.all(0).sum()>=2:out[k+'_intersection']=crossed(X)
  else:out[k]=crossed(X)
 return out
