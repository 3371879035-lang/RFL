"""Formal decision rules (called by the independent auditor, without learner or simulator)."""
import numpy as np
from scipy.stats import t as stud
from collections import Counter,defaultdict
NAMES=['direction','A_opt_minus_sealed','A_opt_minus_clear','A_net_minus_clear','AB_net_minus_sealed','B_net_minus_sealed','B_minus_A_withdraw','B_gain','inc_withdraw_diff','inc_B_gain','other_withdraw_diff','other_B_gain','A_net_minus_sealed_descriptive']
def clean(a):return [float(x) if np.isfinite(x) else None for x in a]
def causal(rows):
 by={(v['r'],v['e']):v for v in rows};roots=sorted(set(k[0] for k in by));blocks=defaultdict(list)
 for r in roots:
  first,A,B=[by[r,e] for e in ('1','A','B')];ar,br=A['arms'],B['arms']
  dn=lambda ar,n:ar['read']['net']-ar[n]['net']
  wa,wb=ar['read']['wd'],br['read']['wd'];dg=wb-wa
  num=[sum(h['hits'][0]-h['hits'][1] for h in (first,A,B))/3,*[ar['read']['sel']-ar[n]['sel'] for n in ('sealed','clear')],dn(ar,'clear'),(dn(ar,'sealed')+dn(br,'sealed'))/2,dn(br,'sealed'),dg,B['gain']]
  den=[1]*7+[wb]
  for typ in ('inc','other'):
   s=int(A['stratum']==typ);num.extend([s*dg,s*B['gain']]);den.extend([s,s*wb])
  num.append(dn(ar,'sealed'));den.append(1)
  blocks[A['block']].append([num,den])
 arr=np.array([np.sum(v,0) for v in blocks.values()],float);assert len(blocks)==32 and all(len(v)==8 for v in blocks.values())
 num,den=arr.sum(0);p=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
 resid=arr[:,0]-arr[:,1]*p
 se=resid.std(0,ddof=1)*np.sqrt(32)/np.where(den,den,1)
 def lower(k):
  l=p-stud.ppf(1-.05/k,31)*se;l[(arr[:,1]>0).sum(0)<2]=np.nan;return l
 lo=lower(13);gates=[p[0]>=.1 and lo[0]>0,lo[1]>-.05 and lo[2]>-.05 and lo[3]>0,lo[4]>0 and lo[5]>0,
   p[6]>=.1 and np.all(lo[6:12]>0) and den[8]>=32 and den[10]>=32]
 A=[v for v in rows if v['e']=='A'];B=[v for v in rows if v['e']=='B'];strata={}
 for typ in ('inc','other','none'):
  aa=[v for v in A if v['stratum']==typ];bb=[v for v in B if v['stratum']==typ]
  strata[typ]=dict(n=len(aa),wd_A=sum(x['arms']['read']['wd'] for x in aa),wd_B=sum(x['arms']['read']['wd'] for x in bb))
 overview={}
 for e in ('1','A','B'):
  er=[v for v in rows if v['e']==e];overview[e]={n:{k:float(np.mean([v['arms'][n][k] for v in er])) for k in ('raw','net','paid','sel')} for n in er[0]['arms']}
 return dict(names=NAMES,points=clean(p),lower=clean(lo),extra_lower_all15=clean(lower(15)),den=den.tolist(),se=clean(se),gates=list(map(bool,gates)),passed=bool(all(gates)),
    both_hits=np.sum([v['hits'] for v in rows],0).tolist(),n_unique_A=sum(v['top']!=-1 for v in A),
    A_selected={n:sum(v['arms'][n]['sel'] for v in A) for n in ('read','sealed','clear')},
    strata=strata,actual_gain_all_B=sum(v['gain'] for v in B)/256,overview=overview,roots=256,episodes=768)
def streams(rows):
 groups=defaultdict(list)
 for r in rows:groups[r['r']].append(r)
 rs=sorted(groups);names=['read','ordinary','fixed','static','clear','inherit'];keys=['raw','net','paid']
 v=np.array([[[np.mean([a['arms'][n][k] for a in groups[r]]) for k in keys] for n in names] for r in rs])
 assert len(rs)==160 and v.shape==(160,6,3) and all(len(g)==7 for g in groups.values())
 x=v[:,0,1,None]-v[:,[1,2],1];mu=x.mean(0)
 var=np.stack([u.var(0,ddof=1)/(4*len(u)) for u in np.array_split(x,2)])
 se=np.sqrt(var.sum(0));df=np.divide(var.sum(0)**2,(var**2/79).sum(0),out=np.full(2,np.inf),where=(var**2).sum(0)>0)
 lo=mu-stud.ppf(.975,df)*se
 def display(a):
  return {n:dict(raw=float(a[:,i,0].mean()),net=float(a[:,i,1].mean()),reservations=int(np.rint(7*a[:,i,2].sum())),cost=float(.012*7*a[:,i,2].sum())) for i,n in enumerate(names)}
 return dict(roots=160,length=7,total=display(v),in_rate=display(v[:80]),out_rate=display(v[80:]),points=clean(mu),lower=clean(lo),extra_lower_all15=clean(mu-stud.ppf(1-.05/15,df)*se),df=clean(df),positive_streams=(x>0).sum(0).tolist(),gates=(lo>0).tolist(),passed=bool(np.all(lo>0)),per_flow=v.tolist(),order=names,columns=keys)

