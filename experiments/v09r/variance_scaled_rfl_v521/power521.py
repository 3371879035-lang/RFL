"""Numeric power audit following successful C only. Does not import policy or simulator."""
from audit521 import *
from scipy.stats import nct
import math
def calc(record,frame,m):
 eligible=record['n'];mu=record['mean'];sd=record['sd']
 assert mu>0 and sd>0
 def power(n):
  return float(nct.sf(t.isf(.05/m,n-1),n-1,mu*.5*np.sqrt(n)/sd))
 lo=1;hi=2
 while power(hi)<.8:hi*=2
 while hi-lo>1:
  mid=(lo+hi)//2
  if power(mid)>=.8:hi=mid
  else:lo=mid
 size=math.ceil(hi*frame/eligible)
 return dict(observed=record,frame=frame,tests=m,alpha=.05/m,half=mu*.5,paired_n=hi,needed=size,power=power(hi),at4096=power(4096*eligible//frame))
def main():
 check("power.lock")
 out={'audit':'VERIFIED','V':dict(audit=sha('V.audit'),variance=read('V.audit')['variance'])}
 for tag in 'EPTABC':
  chain(tag)
  a=read('gate'+tag+'.json')
  assert a['passed'] and all(a['report']['gates'].values())
  out[tag]=a['report']
 c=out['C'];mech=c['mechanism'];ch=c['chain'];mem=c['memory'];st=c['stream']
 f={k:{} for k in ('mechanism','memory','stream')}
 for k in ('Pre','Summary','Mismatch'):
  for met in ['rel','choice']:f['mechanism'][k+'_'+met]=mech['effects'][k][met],768
 for k in 'sd':f['mechanism']['chain_'+k]=ch['end2end']['pair'][k]['per_root'],1536
 f['mechanism']['hold']=ch['anchored']['change'],1536
 f['mechanism']['local_summary']=ch['summary']['difference'],1536
 for k in ('loss','win'):f['memory'][k]=mem['effect'][k],512
 f['memory']['withdraw']=mem['expired']['rate'],512
 f['memory']['gain']=mem['expired']['gain'][1],512
 f['memory']['active_gain']=mem['expired']['reactive_gain'],512
 for name in ['strong','masked','reset','single']:
  for key in (['failure','early','rec','win','time'] if name=='strong' else ['failure']):
   f['stream'][name+'_'+key]=st['delta'][name][key],512
 plan={group:{k:calc(v,n,len(g)) for k,(v,n) in g.items()} for group,g in f.items()}
 save('power.json',plan)
 out['power']=plan
 if max(v['needed'] for g in plan.values() for v in g.values())>4096:
  out['decision']='STOP_POWER';save('RESULTS.json',out);print('VERIFIED STOP_POWER',sha('RESULTS.json'))
 else:print('VERIFIED READY_FORMAL')
if __name__=='__main__':main()
