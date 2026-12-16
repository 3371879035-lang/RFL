"""Post-gate descriptions only. No fitting, new rollout or simulator."""
from audit499 import raw,read,save,ci
from collections import Counter
import numpy as np
D=read('gateT.json')['report']
out={}
for n in ['r','s']:
 arm=D['bills'][n]
 flows=arm['flows']
 out[n]=dict(actions=dict(sum((Counter(f['actions']) for f in flows),Counter())),purchases=arm['all']['n'],later=arm['all']['late']/max(1,arm['all']['n']))
def totals(g):
 b=g['blocks']
 log=[(q,v) for r in b for q,v,pay in r['log'] if pay]
 return [sum(x['loss'] for x in b),sum(x['loss'] for x in b[:2]),sum(len(v['state']) for q,v in log),sum(v['bit']!=3 for q,v in log)]
m=np.array([[totals(g) for g in pair]+[totals(dict(blocks=g['free'])) for g in pair] for pair in raw('T.plan')])
out['budget_order']='RFL,Strong,RFL direct,Strong direct x failures,first 25%,paid steps,paid failures'
for rate,t in [('all',m),('225',m[::2]),('40',m[1::2])]:
 out[rate]=dict(bills=t.sum(0),strong=ci(t[:,1,0]-t[:,0,0]),direct=ci(t[:,2,0]-t[:,0,0]))
H=raw('T.cover');scores=raw('T.cgrade')
counter=Counter()
retained=Counter();tapes=Counter()
for h,p in zip(H,scores,strict=True):
 if not p:continue
 H7=h['coverage'];pool,w=h['second']
 win=set().union(*(set(t['wins'].get(0,[])) for t in p))
 live=win.intersection(H7)
 first7=set(np.argsort(-w,kind='stable')[:7])
 counter[(str(int(bool(win&first7)))+str(int(bool(live))))]+=1
 if not live:continue
 f=h['terminal'];Q=f['menu'];u=f['pick'];P=f['raw'][:,2];J=[Q.index(pool[i]) for i in live]
 name='A' if not u else 'O' if u==1 else 'AB' if len(Q[u])==2 else 'B'
 retained[name]+=1
 retained['AB missed']+=int(name=='AB' and u not in J)
 retained['first slot strict']+=int(H7[0] in live)
 retained['strict above A']+=int(max(P[J])>P[0])
 retained['strict above all singles']+=int(max(P[J])>max(P[i] for i,q in enumerate(Q) if len(q)<2))
 for g in p:
  slots=set(g['wins'].get(0,[]))&live
  if slots:tapes[min(H7.index(i) for i in slots)+1]+=1
out['support']=dict(new_vs_top7=dict(counter),retained=dict(retained),first_hit_slot=dict(tapes))
rows=D['coverage']['details']
out['witness']=[(x['root'],x['hit_ids']) for x in rows if x['pick']]
for name,test in [('all',lambda x:True),('revert',lambda x:x['choice']=='O'),('combo',lambda x:x['choice']=='AB')]:
 a=[x for x in rows if test(x)]
 out['anchor_'+name]=dict(n=len(a),better=sum(x['wins'][1]>x['AO'][0] for x in a),worse=sum(x['wins'][1]<x['AO'][0] for x in a),rescue_harm=np.sum([x['netRH'] for x in a],0))
save('diagnosis.json',out)
