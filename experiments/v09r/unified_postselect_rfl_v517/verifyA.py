"""Numerical checks only. No imports from the controller or simulator."""
from audit517 import read,raw,ci,chain,center,check
import numpy as np
from collections import Counter
def verify_episode(v,q):
 n=len(v['request'])
 assert len(v['state'])==len(v['submitted'])==len(v['executed'])==n and 1<=n<=14
 for tick,(x,a,b) in enumerate(zip(v['state'],v['request'],v['submitted'])):
  x=[*x,tick]
  fired=[d for src,j,lo,hi,d in q if src==a and lo<=x[j]<=hi]
  assert b==(fired[-1] if fired else a) and 0<=b<4
 assert v['hits']==[j for j,(a,b) in enumerate(zip(v['request'],v['submitted'])) if a!=b]
 return n
def budget(row):
 M=0;loss=[];exp=trial=0
 for b in row['blocks']:
  steps=cost=fail=0;pair=[]
  for q,v,paid in b['log']:
   n=verify_episode(v,q);steps+=n
   if paid:pair.append(q);cost+=n
   if v['bit'] is not None:
    M+=1;fail+=int(v['bit']!=3);trial+=int(paid and v['bit']!=3)
   else:assert steps==84
  assert steps==84 and fail==b['loss'] and M==b['nmem'] and len(pair) in (0,2)
  if pair:assert pair[0]!=pair[1]
  exp+=cost;loss.append(fail)
 assert len(loss)==8
 return M,loss,exp,trial
def traincheck(m):
 check('training.lock');check('supp.lock');check('lockP.json')
 aux=raw('support.pkl')
 assert [r for r,_ in aux]==m['ceiling']+read('extra.json')
 roots=sum(m.values(),[])+sum(read('space_roots.json').values(),[])+read('extra.json')
 assert len(set(roots))==len(roots) and min(roots)>11181000000000007
 support={'n':sum(len(v) for _,v in aux),'roots':len(aux),'positive':sum(sum(t[-1]) for _,a in aux for t in a)}
 assert all(len(q)==len(y)==16 and all(i in (0,1) for i in y) for _,rows in aux for _,_,q,axis,y in rows)
 info=[];c=Counter();n=0;ng=0
 for k in range(3):
  sample=raw('fit%d.pkl'%k);stats=read('training%d.json'%k)
  assert [s['r'] for s in sample]==m['fit'][[0,256,640][k]:[256,640,1024][k]]
  rows=[p for s in sample for p in s['pts']]
  n+=len(rows);ng+=sum(len(p['free']) for p in rows)
  for p in rows:
   assert all(p['Q'][j]!=p['a'] for j in p['free'])
   assert p['y'].shape==(8,len(p['Q']),9) and len(p['losses'])==2
   assert np.array_equal(p['x'][:,:83],p['xpost'][:,:83])
   assert np.array_equal(p['x'][:,83:113],p['xpost'][:,113:])
   c[p['cat']]+=1
  assert all(s['n']==n and s['params']==240496 and s['updates']==[400,800,1250][k] and s['gradient']>0 and s['gap']<.0001 and s['prob_cost_gap']<1.e-5 for s in stats) and [a['arm'] for a in stats]==['s','r','d']
  a,b=[np.load('%s%d.npz'%(u,k)) for u in ('r','s')]
  d=np.load('d%d.npz'%k);assert a.files==d.files and sum(d[f].size for f in d.files if f not in ('temp','private'))==240496
  assert a.files==b.files and sum(a[f].size for f in a.files if f not in ('temp','private'))==240496
  equal=sum((a[f]==b[f]).sum() for f in a.files if f not in ('temp','private'))
  assert equal==(read('selection.json')['identical'] if k==2 else stats[1]['identical'])
  bids=[b for s in sample for b in s['paid']]
  for b in bids:
   assert len(b['y'])==3 and b['h']>=28 and all(len(x)==1+len(b['idx']) for x in b['y'])
   assert b['steps']==3*b['h']*(1+len(b['idx'])) and all(i>0 for i in b['idx'])
  info.append(dict(stats=stats,offers=len(bids),paid_steps=sum(z['steps'] for z in bids),first_adv=ci([np.mean([z[0]-z[1] for z in b['y']]) for b in bids]),streams=len(sample),records=sum(budget(s)[0] for s in sample),base_steps=672*len(sample),branch_steps=sum(p['steps'] for p in rows),combo=sum(sum(len(p['Q'][j])==2 for j in p['free']) for p in rows)))
 tmp=read('cal.json');assert len(tmp)==128
 cal={}
 for i,s in enumerate(('r','s','d')):
  a,b=np.load(s+'.npz'),np.load(s+'2.npz')
  assert all(np.array_equal(a[k],b[k]) for k in b.files if k!='temp')
  x,y=np.array([e for d in tmp for e in d[i]]).T
  def ce(t):return (np.logaddexp(0,x/t)-x*y/t).mean()
  t=min(np.arange(50,201)/100,key=ce);assert abs(t-a['temp'])<1e-6
  cal[s]=dict(n=len(x),T=t,before=ce(1),after=ce(t))
 return dict(support=support,rows=info,points=n,untried=ng,categories=dict(c),calibration=cal)
def compare(row,grade):
 Q=row['Q'];f=row['f'];a=row['a'];r=row['receipt'];pred=row['pred']
 assert len(set(Q))==len(Q) and f==[j for j in range(1,len(Q)) if j!=a] and len(f)>=2
 H=row['H'];n=verify_episode(H,())
 assert all(any(src==b and lo<=s[j]<=hi and b!=dest for s,b in zip(H['state'],H['request'])) for ((src,j,lo,hi,dest),) in Q[1:])
 assert n+verify_episode(r['Full'],Q[a])==row['budget']
 assert np.array_equal(pred['Pre'],pred['Sealed'])
 for k,v in r.items():
  verify_episode(v,Q[a]);assert v['state'][0]==H['state'][0]
  if k=='Mismatch':
   assert row['attempts'][k][1]!=row['z']
   assert (v['bit'],len(v['state']),len(v['hits']))==(r['Full']['bit'],len(r['Full']['state']),len(r['Full']['hits']))
  else:assert row['attempts'][k][1]==row['z']
 y=grade[0][:,f,:3].astype(float)
 assert y.shape==(24,len(f),3) and np.array_equal(y[:,:,2],y[:,:,0]*y[:,:,1])
 scores={}
 if 'decisions' in row:
  from verifyRevision import evidence
  evidence(row)
 for k,p in pred.items():
  pp=p[f,:3];assert np.all((pp>=0)&(pp<=1))
  e=pp-y;j=row.get('decisions',{}).get(k,{}).get('pick',pp[:,2].argmax())
  total=np.mean(e**2,(0,1));rel=np.mean(center(e[:,:,2])**2);common=np.mean(e[:,:,2].mean(1)**2)
  assert abs(total[2]-rel-common)<1e-10
  scores[k]=dict(relative=rel,common=common,brier=total,top=int(y[:,j,2].sum()),j=int(j))
 b=pred['Pre'][f,2];v=pred['Full'][f,2];d=center(v-b);cost=np.mean(d*d);gain=2*np.mean(d*center(y[:,:,2]-b))
 assert abs(gain-cost-(scores['Pre']['relative']-scores['Full']['relative']))<1e-10
 pre,post,rep=[scores[k]['j'] for k in ('Pre','Full','Repeat')]
 pr=pred['Repeat'][f,2];wins=y[:,:,2].sum(0)
 flip=bool(v[post]-v[rep]>.05 and pr[rep]-pr[post]>.05 and wins[post]==wins[rep])
 delta=y[:,post,2]-y[:,pre,2]
 proc={}
 for name,baseline,postname in [('process','Summary','Full'),('ordinary','StrongSummary','StrongFull'),('ordinary_pre','StrongPre','StrongFull'),('raw','Summary','Raw'),('shrink','Raw','Full')]:
  pre0,post0=[pred[k][f,2] for k in [baseline,postname]]
  a0,b0=scores[baseline]['j'],scores[postname]['j']
  jump=center(post0-pre0);t=y[:,:,2];diff=t[:,b0]-t[:,a0]
  alignment=2*(jump*center(t-pre0)).mean();move=(jump**2).mean()
  assert abs(alignment-move-(scores[baseline]['relative']-scores[postname]['relative']))<1e-10
  proc[name]=dict(alignment=alignment,move=move,gain=alignment-move,change=a0!=b0,correct=sum(diff>0),harm=sum(diff<0),net=sum(diff),better=sum(diff)>0,worse=sum(diff)<0)
 return dict(proc=proc,scores=scores,cost=cost,alignment=gain,tie=bool(wins[post]==wins[rep]),unsupported=flip,changed=bool(post!=pre),rescue=int((delta>0).sum()),harm=int((delta<0).sum()),fail=H['bit']!=3,activated=bool(r['Full']['hits']),free=len(f),law=row['z'])
def verify(roots):
 hashes=chain('A');tr=traincheck(roots)
 rows=raw('A.plan');y=raw('A.grade')
 assert [r['r'] for r in rows]==roots['A']
 from verifyRevision import report
 rev=report(rows,y)
 out=[compare(p,z) for p,z in zip(rows,y,strict=True)]
 effects={};scores={}
 for k in ('Full','Pre','Sealed','Summary','Mismatch','Repeat','StrongPre','StrongFull','StrongSummary','Raw','SummaryPre','Internal'):
  sub=[z['scores'] for z in out if k in z['scores']]
  scores[k]=dict(n=len(sub),brier=np.mean([v[k]['brier'] for v in sub],0),relative=np.mean([v[k]['relative'] for v in sub]),common=np.mean([v[k]['common'] for v in sub]),top=sum(v[k]['top'] for v in sub))
  if k in ('Pre','Summary','Mismatch','Repeat','StrongFull'):
   effects[k]=dict(relative=ci([z[k]['relative']-z['Full']['relative'] for z in sub],3),full=np.mean([z['Full']['relative'] for z in sub]),top=ci([(z['Full']['top']-z[k]['top'])/24 for z in sub]),top_full=sum(z['Full']['top'] for z in sub))
 counts={k:sum(v[k] for v in out) for k in ('tie','unsupported','changed','rescue','harm','fail','activated','free')}
 align=np.mean([z['alignment'] for z in out]);cost=np.mean([z['cost'] for z in out])
 gates={k:effects[k]['relative']['lo']>0 for k in ('Pre','Summary','Mismatch')}
 gates.update(coverage=scores['Mismatch']['n']>=192,identity=align>cost,choice=counts['rescue']>counts['harm'],repeat=counts['tie']>0 and counts['unsupported']/counts['tie']<=.1)
 strata={}
 for k,S in [('entry_failure',[z for z in out if z['fail']]),('activated',[z for z in out if z['activated']])]+[(str(j),[z for z in out if z['law']==j]) for j in range(3)]:
  strata[k]=dict(n=len(S),gain=ci([z['alignment']-z['cost'] for z in S]),net=sum(z['rescue']-z['harm'] for z in S))
 groups={'all':out,'success':[z for z in out if not z['fail']],'untriggered':[z for z in out if not z['activated']],'matched':[z for z in out if 'Mismatch' in z['scores']],'unmatched':[z for z in out if 'Mismatch' not in z['scores']]}
 groups.update({'failure':[z for z in out if z['fail']],'activated':[z for z in out if z['activated']]})
 groups.update({str(k):[z for z in out if z['law']==k] for k in range(3)})
 def summary(records,key):
  g=[q['proc'][key] for q in records]
  sums={k:sum(r[k] for r in g) for k in ['change','correct','harm','net','better','worse']}
  return dict(**sums,n=len(g),align=np.mean([r['alignment'] for r in g]),move=np.mean([r['move'] for r in g]),effect=ci([r['gain'] for r in g]),top=ci([r['net']/24 for r in g]))
 process={k:summary(g,'process') for k,g in groups.items() if len(g)>1}
 process.update({k:summary(out,k) for k in ('ordinary','ordinary_pre','raw','shrink')})
 gv=np.concatenate([p['gate'][p['f']] for p in rows]);assert len(gv)==counts['free'] and np.all((gv>=0)&(gv<=1))
 process['gate']=[gv.mean(),*np.quantile(gv,[.1,.5,.9])]
 process['DID']=dict(gain=ci([q['proc']['process']['gain']-q['proc']['ordinary']['gain'] for q in out]),top=ci([(q['proc']['process']['net']-q['proc']['ordinary']['net'])/24 for q in out]))
 return dict(revision=rev,process=process,gates=gates,effects=effects,scores=scores,strata=strata,counts=counts,align=align,move=cost,steps=[sum(g['budget'] for g in rows),sum(g['diagnostic'] for g in rows),sum(g[1] for g in y)],train=tr,hashes=hashes,details=out)
