from audit500 import read,raw,save
from collections import Counter
import numpy as np
T=read('gateT.json')['report']
out={}
for key,rate in [('all',None),('225',0),('400',1)]:
 a=[v for v in T['bills']['r']['details'] if rate is None or v['r']%2==rate]
 def contrasts(b):
  if not a:return None
  x=np.array([v[b] for v in a]).sum(0)
  return [x[0]-x[1],x[0]]
 out[key]=dict(n=len(a),pred=contrasts('quoted'),obs=contrasts('actual'))
plans=raw('T.plan')
m=Counter()
for r,s in plans:
 for j,(b,f) in enumerate(zip(r['blocks'],r['free'])):
  k='paid' if any(u[2] for u in b['log']) else 'not_paid'
  m[k]+=1;m[k+'_net']+=f['loss']-b['loss']
  if k=='not_paid' and b['log']!=f['log']:
   m['free_diff']+=1
   if not j or r['blocks'][j-1]['log']==r['free'][j-1]['log'] and all(t['log']==u['log'] for t,u in zip(r['blocks'][:j],r['free'][:j])):
    m['first_diff_unpaid']+=1
out['realized_blocks']=dict(m)
h=raw('T.cover');g=raw('T.cgrade')
p=Counter();examples=[]
for x,y in zip(h,g):
 if not y:continue
 f=x['terminal'];q=f['menu'][f['pick']];w=set();index=x['coverage'][0]
 final=x['second'][0].index(q) if len(q)==2 else -1
 for i,t in enumerate(y):
  hits=t['wins'].get(0,[]);w.update(hits)
  if final in hits:
   vs=t['decisions']['pick']
   examples.append(dict(root=x['r'],t=701+i,AB=q,bits=[v['bit'] for v in vs],actions=[v['executed'] for v in vs]))
 p['top1_'+str(int(index in w))+'_final_'+str(int(final in w))]+=1
 p['top1_tapes']+=sum(index in t['wins'].get(0,[]) for t in y)
out['agreements']=dict(p);out['witnesses']=examples
rows=T['coverage']['details']
out['O_better_than_A']=sum(a['AO'][1]>a['AO'][0] for a in rows)
out['O_better_than_final']=sum(a['AO'][1]>a['wins'][1] for a in rows)
temp=float(np.load('r.npz')['temp'])
out['chosen_pred']=np.mean([1/(1+np.exp(-x['terminal']['raw'][x['terminal']['pick'],2]/temp)) for x,y in zip(h,g) if y])
save('breakdown.json',out)
