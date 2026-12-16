"""Additional descriptive analysis, no simulation, no stage changes."""
from audit496 import raw,read,save,sha
from verifyA import compare
from collections import Counter
import numpy as np
R=read('RESULTS.json');assert R['decision']=='STOP_C'
freq=Counter()
for h,s in zip(raw('P.plan'),raw('P.grade'),strict=True):
 for val in (1,2):
  ix=set(j for j,(a,v,b) in enumerate(h['repairs']) if v['bit']==val)
  if ix:
   key=str(val)
   freq['roots'+key]+=1;freq['A'+key]+=len(ix)
   freq['B'+key]+=sum(len(h['repairs'][j][2]) for j in ix)
   for prefix,valid in [('any',lambda z:True),('same',lambda z:z==val)]:
    n=sum(any(j in ix and valid(z['a'][j][0]) for j in z['wins']) for z in s)
    freq[prefix+'strict_tape'+key]+=n;freq[prefix+'strict_root'+key]+=int(n>0)
stats=Counter();cases=[];first=[];group=Counter()
for p,(g,_),d in zip(raw('chain.plan'),raw('chain.grade'),R['C']['chain']['details'],strict=True):
 if d['origin']==0:first.append(str(p['a']))
 if not d['repair']:continue
 for key in ['reproduced','physical','all_b','seven']:
  stats[key+'_roots']+=int(d[key]>0);stats[key+'_tapes']+=d[key]
 q=p['Q'];a=p['receipt'];keys=[]
 for aa,(r,j,lo,hi,t) in [u for u in q if len(u)==2]:
  i=next(i for i,(s,b,x) in enumerate(zip(a['state'],a['request'],a['submitted'])) if b==r and lo<=(*s,i)[j]<=hi and t!=x)
  keys.append((i,t))
 group[str(len(set(keys)))]+=1
 if d['full'].get('strict',0):
  from verifyC import classify
  j=p['full'][0];ix=[1,0,q.index(q[j][1:]),j]
  cases.append(dict(root=p['r'],q=q[j],wins=[sum(t[k][0]==3 for t in g) for k in ix],
   traces=[(701+n,[(t[k][0],list(t[k][1])) for k in ix]) for n,t in enumerate(g) if classify(t,q,j)=='strict']))
out=[compare(p,g)['proc']['process'] for p,g in zip(raw('mechanism.plan'),raw('mechanism.grade'),strict=True)]
switch={k:sum(z[k] for z in out) for k in ('change','better','worse','correct','harm','net')}
prices={}
for tag in ('B','stream'):
 a=np.array(read(tag+'.prices.json')['rows']);w=a[a[:,5]==1]
 prices[tag]=dict(points=len(a),paid=len(w),negative_pool=int(sum(w[:,3]<0)),also_best=int(w[:,6].sum()),avg=w.mean(0))
save('diagnosis.json',dict(result=sha('RESULTS.json'),support=freq,first=Counter(first),groups=group,chain=stats,witness=cases,competitors=switch,prices=prices))
