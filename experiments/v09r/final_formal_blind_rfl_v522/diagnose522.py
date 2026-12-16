"""After STOP_T. Only frozen root logs, no new calls, no policy selection."""
from audit522 import *
from collections import Counter,defaultdict
r=read("RESULTS.json")
assert r['decision']=='STOP_T'
z=r['T'];c=z['coverage'];p=c['post']
def group(xs):
 return dict(n=len(xs),strict_roots=sum(x['strict']>0 for x in xs),strict_tapes=sum(x['strict'] for x in xs),
  expected=sum(x['delta']*32 for x in xs),actual=sum(round(32*(x['obs'][0]-x['obs'][1])) for x in xs),
  rescues=sum(round(x['obs'][0]*32) for x in xs),harms=sum(round(x['obs'][1]*32) for x in xs))
g={};strict_rows=[]
for label,condition in [('accepted',lambda x:x['delta']>0),('rejected',lambda x:x['delta']<=0),('raw',lambda x:x['p'][0]>x['p'][1])]:
 xs=[x for x in p['rows'] if condition(x)]
 g[label]=group(xs);g[label+'_strict']=group([x for x in xs if x['strict']])
for x in p['rows']:
 if x['strict']:strict_rows.append(dict(root=x['root'],accepted=x['delta']>0,axis=x['axis'],**group([x])))
print(g)
print([(x['root'],x['accepted'],x['strict_tapes'],x['actual']) for x in strict_rows])
table=defaultdict(list);m=defaultdict(list)
data=raw('T.cover')
for q,w in zip([u for u in data if u['o']['bit']==0],c['end2end']['details'],strict=True):
 assert q['r']==w['root']
 a,b=[q['chains'][k]['a'][0] for k in 'rs']
 def name(x):return 'global' if x[2:4]==(-100,100) else 'local'
 diff='same' if a==b else 'scope' if a[0]==b[0] and a[4]==b[4] else 'action'
 table[diff].append(w);m['r_'+name(a)+'_s_'+name(b)].append(w)
def agg(w):
 return dict(n=len(w),**{k:sum(x['r'][k]-x['s'][k] for x in w) for k in ('A','F','rescue','harm')})
parts={k:agg(w) for k,w in {**m,**table}.items()}
print(parts)
def contrast(a):return ci([(u['r'][a]-u['s'][a])/32 for u in c['end2end']['details']])
assert contrast('F')==c['end2end']['pair']['s']['per_root']
flow=[sum(b['loss'] for b in s['blocks'])-sum(b['loss'] for b in r['blocks']) for r,s in raw('T.plan')]
wtl=[sum(np.sign(flow)==i) for i in (1,0,-1)]
print(wtl)
aux={k:z['transfer'][k]['first'] for k in ['Summary','Mismatch']}
aux.update(chain_s=contrast('F'),local_summary=c['summary']['difference'],reset=None,memory_win=None)
save('diagnosis.json',dict(results=sha('RESULTS.json'),exploratory=aux,funnel=g,witnesses=strict_rows,scope=parts,flow_wtl=wtl))
