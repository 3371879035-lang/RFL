"""Own-policy proposals. All initial edits fixed before their receipts, balance before future tapes."""
from core534 import *
from mix534 import menu
from coverage534 import greedy
from switch534 import nomination,ranks,keyfor
def propose(row):
 r,phase=row
 scene=task(r,0,11,native.schedule(r,'flow',1)[0])
 o=play(scene);h=dict(r=r,o=o)
 if o['bit']!=0:return h
 opts=[(a,) for a in active(o)]
 h.update(opts=opts,arms={})
 for arm in 'rsd':
  name=('base_' if phase=='cv' else '')+arm+'2'
  s=State(0,[],None);s.observe((),o,False);s.name=name
  score=s.estimate(opts,s.left)[:,11];order=np.argsort(-score,kind='stable').tolist()
  ids=[order[0]]
  if phase=='cv':
   seen={replay(opts[ids[0]],o)}
   for j in order[1:]:
    key=replay(opts[j],o)
    if key not in seen:ids.append(j);seen.add(key)
    if len(ids)==3:break
   ids=(ids+[j for j in order if j not in ids])[:3]
   assert len(ids)==3
  h['arms'][arm]=dict(score=score,ids=ids)
 for arm in 'rsd':
  line=h['arms'][arm]
  line['receipts']=[play(scene,opts[j]) for j in line['ids']]
 return h
def matched(hist,phase):
 expanded=not Path('replica.json').exists() and phase!='cv'
 bins={a:{} for a in 'rsd'}
 for i,h in enumerate(hist):
  for a,x in h.get('arms',{}).items():
   for l,v in enumerate(x['receipts']):
    if expanded or v['bit'] in (1,2) and v['executed']!=h['o']['executed']:
     key=h['r']%4+4*({0:1,3:2}.get(v['bit'],0) if expanded else int(l!=0))
     order=hashlib.sha256(f"{phase}:{h['r']}:{l}".encode()).hexdigest()
     bins[a].setdefault(key,[]).append((order,i,l))
 out=[]
 for b in range(12 if expanded else 8 if phase=='cv' else 4):
  take=min(len(x.get(b,[])) for x in bins.values())
  for a in 'rsd':
   for _,i,l in sorted(bins[a].get(b,[]))[:take]:
    h=hist[i];x=h['arms'][a];u=h['opts'][x['ids'][l]]
    out.append((h['r'],a,l,h['o'],u,x['receipts'][l],phase))
 return out
def prepare(item):
 r,arm,l,o,a,v,phase=item
 name=('base_' if phase=='cv' else '')+arm+'2'
 s=State(0,[],None);s.observe((),o,False);s.observe(a,v,False);s.name=name
 pool=[a+(b,) for b in active(v)]
 scores=s.estimate(pool,s.left)[:,11]
 ids=greedy(scores,v,pool,table());Q=menu(s,pool,ids)
 m,x=history(s.M,0),s.query(Q,s.left)
 if arm=='d':m,x=brief(m,x)
 g=dict(r=r,arm=arm,l=l,a=a,v=v,pool=pool,score=scores,ix=ids,q=Q,m=m,x=x)
 if phase in ('post','trial'):
  g['arms']={}
  for short in (False,True):
   if short and (arm=='d' or v['bit'] in (0,3)):continue
   k=keyfor(arm+('_summary' if short else ''),v['bit'])
   out=head(load(name),m,x,short)
   g['arms'][k]=dict(out=out,q=Q,**nomination(out,Q,v['bit'],ranks()[k].mean(0) if phase=='trial' else None))
   if phase=='trial':g['arms'][k]['plain']=nomination(out,Q,v['bit'])
 return g
def collect(phase):
 check(phase+'.lock')
 roots=read('roots.json')['marginal' if phase=='cv' else phase]
 h=jobs(propose,[(r,phase) for r in roots])
 dump(phase+'.history',h)
 candidates=matched(h,phase)
 print(phase,'balanced menu count',Counter((a,int(l>0)) for r,a,l,*_ in candidates),flush=True)
 plans=jobs(prepare,candidates)
 dump(phase+'.plan',plans)
 seal(phase+'.seal',[phase+'.history',phase+'.plan',phase+'.lock'])
 put(phase+'.open',dict(time=time.time(),seal=sha(phase+'.seal')))
 return plans
