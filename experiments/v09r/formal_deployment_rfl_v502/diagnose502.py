"""Post-stop diagnostics. Sealed ledgers only. No model loading beyond scalar temperature."""
from audit502 import *
from collections import Counter
def review(path):
 def blob(name):return raw(path/name)
 t=read(path/'RESULTS.json')['T'];c=t['coverage']
 info={x['root']:x for x in c['details']}
 temp=float(np.load(path/'r.npz')['temp'])
 rows=[]
 for g,proof in zip(blob('T.cover'),blob('T.cgrade'),strict=True):
  if not proof:continue
  x=info[g['r']];d=g['terminal'];p=1/(1+np.exp(-np.clip(d['raw'][:,2]/temp,-30,30)))
  j=d['pick'];q=d['menu'][j]
  z=dict(root=g['r'],axis=x['axis'],action=x['choice'],menu=j,hit=x['pick'],refhit=x['ref'],firsthit=x['firsthit'],cover=x['cover'],pred=float((p[j]-p[0])*32),gain=x['wins'][1]-x['AO'][0],A=x['AO'][0],net_ref=x['wins'][1]-x['wins'][0],net_sum=x['wins'][1]-x['swins'],sum_change=d['summary']!=j,events=[],rescue=x['netRH'][0],harm=x['netRH'][1])
  for i,entry in enumerate(proof):
   o,a,b,u=[h['bit'] for h in entry['decisions']['pick']]
   z['events'].append((o,a,b,u))
  assert z['gain']==z['rescue']-z['harm']
  rows.append(z)
 def tab(rows):
  return dict(n=len(rows),positive=sum(r['gain']>0 for r in rows),negative=sum(r['gain']<0 for r in rows),**{k:sum(r[k] for r in rows) for k in ('pred','gain','rescue','harm','A','net_ref','net_sum','hit')})
 split={name:tab([x for x in rows if fn(x)]) for name,fn in [('all',lambda x:True),('with_hit',lambda x:x['hit']),('no_hit',lambda x:not x['hit']),('ref_only',lambda x:x['refhit'] and not x['hit']),('only_pick',lambda x:x['hit'] and not x['refhit']),('sum_change',lambda x:x['sum_change']),('top1',lambda x:x['menu']==3),('only_top',lambda x:x['firsthit']),('timefirst',lambda x:x['axis']==1)]}
 for j in ['AB','O','B','A']:split[j]=tab([x for x in rows if x['action']==j])
 h=Counter();e=Counter()
 for x in rows:
  for o,a,b,u in x['events']:
   if u==3 and a!=3:h['O'+str(o)]+=1
   if a==3 and u!=3:e['O'+str(o)]+=1;e['lost_to_'+str(u)]+=1
 rr=sorted([x for x in rows if x['menu']!=0],key=lambda x:x['pred'])
 for i,index in enumerate(np.array_split(np.arange(len(rr)),4)):split['Q'+str(i+1)]=tab([rr[j] for j in index])
 flow=Counter()
 for r,s in blob('T.plan'):
  diff=sum(b['loss'] for b in s['blocks'])-sum(b['loss'] for b in r['blocks'])
  flow[str(int(np.sign(diff)))]+=1
 return dict(loss_by_code=dict(e),rescue_by_code=dict(h),split=split,flows=dict(flow))
if __name__=='__main__':
 check('T.finish');check('T.seal')
 out={n:review(Path(p)) for n,p in [('v501','../unified_deployment_rfl_v501'),('v502','.')]}
 save('diagnosis.json',out)
 for n,v in out.items():
  print(n,v['flows'],v['rescue_by_code'],v['loss_by_code'])
  for k,z in v['split'].items():print(k,*[round(w,2) for w in z.values()])
