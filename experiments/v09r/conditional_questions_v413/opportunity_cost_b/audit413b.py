"""Stored audit from native trajectories + frozen actor; no calls to the task environment."""
from bcost import *
from audit407 import reconstruct,nsteps
from collections import defaultdict
def audit_wave(dp,M,forbidden):
 R={};marks={};take=Counter()
 with gzip.open(dp/'native.jsonl.gz','rb') as f:
  for ix,line in enumerate(f):
   a=json.loads(line);k,stage,tag=a[:3]
   if tag in ('episode','edit','ref'):
    ky=(k,a[3]);assert ky not in R;R[ky]=(a,ix);take.update(episodes=1,steps=nsteps(a))
    if tag=='edit':take['conditional_edits']+=1
    if tag=='ref':take['refs']+=1
   elif tag in ('issue_B','q412','s412','ticket413','lock413','seal413','question413','read413'):
    ky=(k,tag,a[3]);assert ky not in marks;marks[ky]=(a,ix)
 stats=Counter();costs={n:Counter() for n in ARMS}
 for k in 'UT':
  cases=read(dp/(k+'_cases.json'));blocks=read(dp/(k+'_blocks.json'));seal,iseal=marks[k,'seal413',-1]
  assert seal[4]==[[n,r['final']] for n,r in enumerate(cases) if 'q' in r]
  uq=set();ur=set();ua=set();realTargets={};realOffers={};preds={}
  for n,r in enumerate(cases):
   assert r['n']==n and r['rt'] not in forbidden
   h,g=r['h'],r['g'];ba,ix0=R[k,r['first'][0]];rf,ix1=R[k,r['first'][1]]
   assert ba[4:6]==rf[4:6]==[h,-1] and bool(ba[8]&g)==(not bool(r['failed'])) and marks[k,'issue_B',h][1]<ix0<ix1
   for cs in costs.values():cs.update(ordinary_rollouts=2,ordinary_steps=nsteps(ba)+nsteps(rf))
   stats.update(ordinary=1,failed=bool(r['failed']))
   if 'q' not in r:
    assert (k,'ticket413',h) not in marks and (k,'q412',h) not in marks;continue
   stats['eligible']+=1;q,s,b=r['q'],r['s'],r['b0'];f,ss,t=r['first_test'],r['second_test'],r['third']
   m0=marks[k,'q412',h];m1=marks[k,'s412',h];m2=marks[k,'ticket413',h];lk=marks[k,'lock413',h]
   assert m0[0][4]==q and m1[0][4]==s and m2[0][4]==r['last'] and lk[0][4]==r['final'] and ix1<m0[1]<m1[1]<m2[1]<lk[1]<iseal
   def ledger(f,tape,lo,hi,js,stage):
    a,x=R[k,f['ids'][0]];r0,y=R[k,f['ids'][1]];assert a[4:6]==r0[4:6]==[h,tape] and lo<x<y<hi and a[1]==r0[1]==stage;assert set(map(int,f['ids'][2]))==set(map(int,f['y']))==set(js)
    ds={}
    for jj in set(js):
     e,ix=R[k,f['ids'][2][str(jj)]];assert e[1]==stage and y<ix<hi and reconstruct(a,r0,e,r['opts'][jj],g)==f['y'][str(jj)];ds[jj]=nsteps(e)+nsteps(a)+nsteps(r0)
    return ds
   c1=ledger(f,0,m0[1],m1[1],[q],'probe');c2=ledger(ss,1,m1[1],m2[1],[s],'second');c3=ledger(t,2,m2[1],lk[1],r['last'].values(),'third')
   o=f['y'][str(q)];v=ss['y'][str(s)]
   keys,x=features(design(ba[9],g,r['opts']),r['opts'],g,q,s,o,v);preds[n]=M.predict(keys,x)
   for arm in ARMS:
    j=r['last'][arm];assert samekeep(q,o[1],s,v[1],j,t['y'][str(j)][1])==r['final'][arm];costs[arm].update(tickets=3,paid_rollouts=9,paid_steps=c1[q]+c2[s]+c3[j])
   if n<16:
    pending=[j for j in dict.fromkeys((s,b)) if r['final']['v411']==-1 and all(a[1]==0 for jj,a in ((q,o),(s,v),(b,t['y'][str(b)])) if jj==j)]
    assert pending==r['pending']
   assert len(r['future']) in (0,8);js={j for j in r['final'].values() if j>=0}
   for tt,hf in enumerate(r['future'],4):
    js0=set(map(int,hf['y']));assert js.issubset(js0)
    ledger(hf,tt,iseal,10**15,js0,'independent')
   if not r['future']:assert not js
  for B in blocks:
   an,aj=B['anchor'];tn,tj=B['target'];target=cases[tn];prog=B['program'];qs=B['offers'];h=target['h'];pc,ic=marks[k,'question413',h];rc,ir=marks[k,'read413',h]
   assert 0<=an<16 and 44<=tn<64 and an not in ua and tn not in ur and 2<=len(qs)<=3 and aj in cases[an]['pending'] and target['b0']!=tj
   assert ic<ir<marks[k,'ticket413',h][1] and marks[k,'lock413',cases[an]['h']][1]<ic
   assert all(marks[k,'s412',cases[n]['h']][1]<ic for n in [tn]+[n for n,j in qs])
   assert pc[4]=={f:v for f,v in B.items() if f not in ('w','obs')} and rc[4:]==[B['w'],B['obs'],target['last']]
   ua.add(an);ur.add(tn);realTargets[tn]=B
   def desc(n,j):return n,j,*preds[n]
   for n,j in [B['anchor'],*qs,B['target']]:
    assert [cases[n]['g'],*cases[n]['opts'][j]]==prog
   for z,(n,j) in enumerate(qs):
    assert 16<=n<44 and n not in uq and ic<marks[k,'ticket413',cases[n]['h']][1]<marks[k,'lock413',cases[n]['h']][1]<ir
    uq.add(n);realOffers[n]=(j,z,B);np.testing.assert_allclose([a[j] for a in preds[n]],B['forecasts'][z],rtol=1e-7,atol=1e-9)
    assert all(str(j) in f['y'] for f in cases[n]['future']) and len(cases[n]['future'])==8
   b=target['b0'];assert len(target['future'])==8 and all(str(tj) in f['y'] and str(b) in f['y'] for f in target['future'])
   for z,j in enumerate((tj,b)):np.testing.assert_allclose([a[j] for a in preds[tn]],B['target_f'][z],rtol=1e-7,atol=1e-9)
   p=plan([desc(n,j) for n,j in qs],desc(tn,tj),b,B['plan']['uniform_draw'],[cases[n]['b0'] for n,j in qs])
   assert p['indices']==B['plan']['indices'];np.testing.assert_allclose(p['criteria'],B['plan']['criteria'],atol=1e-10)
   assert abs(p['dc']-B['plan']['dc'])<1e-9 and abs(p['dg']-B['plan']['dg'])<1e-9
   for arm,qi in p['indices'].items():
    if qi<0:assert B['obs'][arm] is None;pr=.5
    else:
     n,j=qs[qi];rq=cases[n];z=rq['third']['y'][str(j)];assert rq['last'][arm]==j and z==B['obs'][arm]
     cat=max(0,category(z)-1);G,C=preds[n];pr=.5 if arm=='no_read' else float(post(five(G[j,:6]),five(C[j,:6]))[cat])
    assert abs(pr-B['w'][arm])<1e-10 and target['last'][arm]==(tj if decision(p['dg'],p['dc'],pr) else b)
  for n,r in enumerate(cases):
   if 'q' not in r:continue
   for arm in ARMS:
    if n in realTargets and arm!='v411':continue
    j=r['b0']
    if n in realOffers:
     a,z,B=realOffers[n]
     if B['plan']['indices'].get(arm)==z:j=a
    assert r['last'][arm]==j
  stats.update(blocks=len(blocks),offers=len(uq))
 return stats,take,costs
def source(a):
 i,out=a
 forbidden=set()
 for j in range(8):
  with np.load(P/'fit1'/f'practice_{j}.npz') as d:forbidden.update(map(int,d['ids']))
 M=Actor(P/'fit1'/'actor.npz');stats=Counter();phys=Counter();cost={n:Counter() for n in ARMS}
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  s,p,c=audit_wave(dp,M,forbidden);stats.update(s);phys.update(p)
  for n in ARMS:cost[n].update(c[n])
 return dict(i=i,counts=stats,physical=phys,cost=cost)
if __name__=='__main__':
 out=H/sys.argv[1];run=read(out/'exit.json');head=read(out/'start.json');assert run['complete'] and head['freeze']==sha(P/'fit1'/'actor.npz') and all(sha(H/n)==v for n,v in head['hashes'].items());t=time.monotonic()
 with ProcessPoolExecutor(len(head['ids'])) as ex:rows=list(ex.map(source,[(i,out) for i in head['ids']]))
 for a,b in zip(rows,run['workers']):
  assert a['i']==b['i'] and all(v==a['counts'][k] for k,v in b['counts'].items()) and a['physical']==b['physical']
  for c in a['cost'].values():assert c['tickets']==3*a['counts']['eligible'] and c['paid_rollouts']==9*a['counts']['eligible']
 dump(out/'audit.json',dict(complete=True,wall=time.monotonic()-t,by_source=rows));print([(a['i'],a['counts']) for a in rows])
