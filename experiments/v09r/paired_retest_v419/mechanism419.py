"""Read-only, split-half diagnosis on practice held-out funded windows; no model selection/exam access."""
from exam419 import *
def compute(o,wire):
 data=P19/('wire_practice' if wire else 'practice1');M=oldactor(False);C=learned(wire);rows=[]
 for it in read(data/'audit.json')['workers']:
  f=data/f"data_{it['i']}.npz";assert sha(f)==it['sha']
  with np.load(f) as Z:
   val=np.flatnonzero((Z['fund']>0)&((Z['window']%5==4) if not wire else True))
   for left in range(0,len(val),192):
    ix=val[left:left+192];s=Z['first'][ix];inc=Z['inc'][ix];I=np.arange(len(ix));O=Z['O'][ix];Y=Z['Y'][ix];ctx=context(M,Z['root'][ix],Z['px'][ix],Z['stats'][ix],inc);d=describe(M,*ctx,inc,s,Z['receipt'][ix]);h,rr,j,mom=C.predict(d);mg=np.divide(mom,j,out=np.zeros_like(mom),where=j>0);ar=d['route'][I[:,None],0,O[I,:,s]];ass=d['route'][I[:,None],1,O[I,:,1-s]];ab=ar*3+ass
    for q in range(len(ix)):
     fq=[np.bincount(section,minlength=9)/6 for section in (ab[q,:6],ab[q,6:])];ut=[y.mean(0) for y in (Y[q,:12],Y[q,12:])];gg=[(u[None,:]-u[:,None]).ravel() for v in ut for u in [np.array([0.,v[s[q]],v[1-s[q]]])]];dy=[float(a@b) for a,b in zip(fq,gg)]
     rows.append(dict(inc=int(inc[q]),prior=d['p0'][q],pr=j[q],mg=mg[q],fq=fq,gg=gg,dy=dy,pred=h[q],raw=d['raw'][q],old=d['oldgap'][q],ridge=rr[q]))
 def calc(z):
  if not z:return dict(n=0)
  counts=Counter();ac=Counter();errors=defaultdict(list);ps=[[],[]];qs=[[],[]]
  for r in z:
   a,b=r['dy'];counts['both_nonzero']+=bool(a and b);counts['both_zero']+=not(a or b);counts['opposite_nonzero']+=a*b<0;counts['same_nonzero']+=a*b>0;counts['one_nonzero']+=bool(a)!=bool(b);ps[0].append(a);ps[1].append(b)
   for k in (0,1):
    j=1-k;f,g,y=r['fq'][k],r['gg'][k],r['dy'][j];truth=r['fq'][j];rval=dict(pair=r['pred'],ridge=r['ridge'],v418=r['old'],raw=r['raw'],zero=0.,real_split_route_only=f@r['mg'],real_split_consequences_only=r['pr']@g,both_real_splits=r['dy'][k])
    for n,v in rval.items():errors[n].append((v-y)**2)
    for n in ('prior','pr'):
     p=r[n];ac[n+'_joint_logloss']+=float(-(truth*np.log(np.maximum(p,1e-12))).sum());ac[n+'_joint_brier']+=float(1+(p*p).sum()-2*p@truth)
    qs[k].append(1-f[[0,4,8]].sum())
  def corr(a,b):
   return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
  return dict(n=len(z),outcome_split_signs=counts,independent_half_delta_correlation=corr(*ps),independent_half_route_disagreement_correlation=corr(*qs),split_delta_means=[float(np.mean(q)) for q in ps],half_target_mse={n:float(np.mean(v)) for n,v in errors.items()},route_scores={n:s/(2*len(z)) for n,s in ac.items()})
 from collections import defaultdict
 return {name:calc([r for r in rows if r['inc']==j]) for j,name in [(0,'opened'),(1,'supported')]}
if __name__=='__main__':
 wire=sys.argv[1]=='wire';o=P19/('wire_fit' if wire else 'fit1');r=compute(o,wire);dump(o/'mechanism.json',r);print('held-out funded roots',[(k,v['n']) for k,v in r.items()])

