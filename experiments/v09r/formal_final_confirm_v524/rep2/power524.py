"""v524 prospective planning and final numerical tests. No policy or environment imports."""
from audit524 import read,save,sha,check
import math
from scipy.stats import t,nct,binom,beta
ALPHA={'mechanism':.05/7,'memory':.05/3,'stream':.05/7}
def endpoints(c):
 m,h,b,s=(c[k] for k in ('mechanism','chain','memory','stream'))
 rows={'mechanism':{},'memory':{},'stream':{}}
 for k in ['Pre','Summary','Mismatch']:
  rows['mechanism'][k+'_relative']=m['effects'][k]['rel'],'mechanism'
 rows['mechanism']['Pre_choice']=m['effects']['Pre']['choice'],'mechanism'
 rows['mechanism']['hold']=h['anchored']['change'],'chain'
 rows['mechanism']['chain_d']=h['end2end']['pair']['d']['per_root'],'chain'
 rows['memory']={'withdraw':(b['expired']['rate'],'memory'),'gain':(b['expired']['gain'][1],'memory'),'loss':(b['effect']['loss'],'memory')}
 for name in ['strong','masked','single']:
  for k in (['failure','early','win','time','rec'] if name=='strong' else ['failure']):
   rows['stream'][name+'_'+k]=s['delta'][name][k],'stream'
 aux=dict(reset=s['delta']['reset']['failure'],chain_s=h['end2end']['pair']['s']['per_root'],Mismatch_choice=m['effects']['Mismatch']['choice'],memory_win=b['effect']['win'],local_summary=h['summary']['difference'],Summary_choice=m['effects']['Summary']['choice'])
 def unadj(v):
  n=v['n'];a=v['mean'];sd=v['sd'];d=t.ppf(.975,n-1)*sd/math.sqrt(n)
  return dict(n=n,mean=a,sd=sd,lo=a-d,hi=a+d)
 return rows,{k:unadj(v) for k,v in aux.items()}
def continuous(v,frame,group,panel):
 alpha=ALPHA[group];a=v['mean']/2;sd=v['sd']
 def power(n):
  if n<2 or a<=0 or sd<=0:return 0.
  return float(nct.sf(t.isf(alpha,n-1),n-1,math.sqrt(n)*a/sd))
 low=1;high=2
 while high<2**30 and power(high)<.8:high*=2
 if power(high)<.8:high=None
 else:
  while high-low>1:
   mid=(high+low)//2
   if power(mid)>=.8:high=mid
   else:low=mid
 return dict(observed=v,alpha=alpha,half=a,panel=panel,required_valid=high,needed=math.ceil(high*frame/v['n']) if high else None,at4096=power(4096*v['n']//frame))
def repeat_power(n,p):
 if not n:return 0.
 alpha=ALPHA['mechanism']
 k=int(binom.ppf(alpha,n,.1))
 if binom.cdf(k,n,.1)>alpha:k-=1
 return float(binom.cdf(k,n,p))
def plan(c):
 rows,aux=endpoints(c)
 base=dict(mechanism=768,chain=1536,memory=512,stream=512)
 a={g:{k:continuous(v,base[p],g,p) for k,(v,p) in items.items()} for g,items in rows.items()}
 x,n=c['mechanism']['repeat'];p=(.1+x/n)/2
 rep={j:repeat_power(j*n//768,p) for j in range(768,4097,128)}
 a['mechanism']['Repeat']=dict(panel='mechanism',count=x,valid=n,alpha=ALPHA['mechanism'],half_rate=p,needed=next((j for j,z in rep.items() if z>=.8),None),at4096=rep[4096])
 assert [len(q) for q in a.values()]==[7,3,7]
 hits=c['chain']['local']['roots'][-1];rate=hits/3072
 def prob(j):return float(binom.sf(5,j,rate))
 idx=next((j for j in range(6,4097) if prob(j)>=.8),None)
 extra=dict(panel='chain',hits=hits,half_rate=rate,needed=idx,at4096=prob(4096))
 need={};impossible=[]
 for key in base:
  vals={name:d['needed'] for fam in a.values() for name,d in fam.items() if d['panel']==key}
  if key=='chain':vals['strict']=idx
  impossible.extend([k for k,v in vals.items() if v is None or v>4096])
  size=max([2048 if key=="chain" else base[key]]+[v or 4097 for v in vals.values()])
  size=math.ceil(size/128)*128
  if key=='mechanism':
   while size<=4096 and rep[size]<.8:size+=128
  if size>4096 and not any(k in impossible for k in vals):impossible.append(key)
  need[key]=size if size<=4096 else None
 return dict(tests=a,strict=extra,sizes=need,exploratory=aux,failed=impossible,passed=not impossible)
def finaltests(c):
 rows,aux=endpoints(c)
 tests={}
 for g,items in rows.items():
  al=ALPHA[g];tests[g]={}
  for k,(v,_) in items.items():
   n=v['n'];mu=v['mean'];sd=v['sd']
   bound=mu-t.isf(al,n-1)*sd/math.sqrt(n)
   pv=float(t.sf(mu*math.sqrt(n)/sd,n-1)) if sd else 1.
   tests[g][k]=dict(n=n,mean=mu,sd=sd,lower=bound,p=pv,p_adj=min(1.,pv*(.05/al)),passed=sd>0 and bound>0)
 x,n=c['mechanism']['repeat']
 upper=beta.isf(ALPHA['mechanism'],x+1,n-x) if x<n else 1.
 tests['mechanism']['Repeat']=dict(count=x,valid=n,upper=upper,p=binom.cdf(x,n,.1),passed=n>0 and upper<.10)
 count=c['chain']['local']['roots'][-1]
 return dict(families=tests,strict=count,exploratory=aux,passed=count>=6 and all(v['passed'] for fam in tests.values() for v in fam.values()))
def settle(report):
 check('lockC.json')
 p=plan(report['C'])
 save('power.json',p)
 report['power']=p
 if not p['passed']:
  report['decision']='STOP_POWER'
  save('RESULTS.json',report)
  print('VERIFIED STOP_POWER',sha('RESULTS.json'))
 else:
  save('development.json',report)
  print('VERIFIED READY_FORMAL',sha('development.json'))
