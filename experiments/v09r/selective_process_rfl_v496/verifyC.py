"""Pure numerical settlement of all C panels; never import any policy or physics."""
from audit496 import read,raw,chain,ci,center,check,sha
from verifyA import verify_episode,compare
from verifyB import metrics
import numpy as np
from collections import Counter
def data(f):
 a,b=raw(f+'.plan'),raw(f+'.grade');assert len(a)==len(b)
 return list(zip(a,b))
def sumci(x):
 return ci(x) if len(x)>1 else dict(n=len(x),mean=np.mean(x) if len(x) else None,lo=None,hi=None)
def mechan(pairs):
 out=[compare(p,g) for p,g in pairs]
 effects={}
 for k in ('Pre','Summary','Mismatch','Repeat','StrongFull'):
  s=[z['scores'] for z in out if k in z['scores']]
  effects[k]=dict(n=len(s),rel=ci([v[k]['relative']-v['Full']['relative'] for v in s],3),
    choice=ci([(v['Full']['top']-v[k]['top'])/24 for v in s],3),
    top=[sum(v[a]['top'] for v in s) for a in ('Full',k)])
 rev=sum(z['unsupported'] for z in out);ties=sum(z['tie'] for z in out)
 gates={'relative_'+k:effects[k]['rel']['lo']>0 for k in ('Pre','Summary','Mismatch')}
 gates.update({('choice_'+k):effects[k]['choice']['mean']>0 for k in ('Pre','Summary','Mismatch')})
 gates.update(matching=effects['Mismatch']['n']>=384,repeat=ties>0 and rev/ties<=.1)
 return dict(effects=effects,repeat=[rev,ties],gates=gates,arms={k:dict(top=sum(z['scores'][k]['top'] for z in out),rel=np.mean([z['scores'][k]['relative'] for z in out])) for k in out[0]['scores'] if k!='Mismatch'})
def diverge(a,b):return any(u!=v for u,v in zip(a,b))
def classify(t,Q,k):
 if len(Q[k])!=2:return 'none'
 (a,pa),(o,po)=t[:2];b,pb=t[Q.index(Q[k][1:])];u,pu=t[k]
 if not(o==0 and a in (1,2) and u==3 and diverge(pa,po)):return 'none'
 if b==3:return 'prevention' if not diverge(pu,pb) else 'B_sufficient'
 if diverge(po,pb) and diverge(pa,pu) and diverge(pb,pu):return 'strict'
 return 'conditional'
def chainpanel(pairs):
 rows=[]
 for p,(y,proof) in pairs:
  Q=p['Q'];assert Q[:2]==[p['a'],()] and len(y)==32
  candidates,fs=p['first'];pool,ss=p['second']
  assert candidates[np.argmax(fs)]==p['a']
  assert all(q[:1]==p['a'] for q in pool)
  selected=[p['a'],()]
  for ix in np.argsort(-ss,kind='stable')[:7]:
   u=pool[ix];selected.extend((u[1:],u))
  assert Q==list(dict.fromkeys(selected))
  verify_episode(p['o'],());verify_episode(p['receipt'],p['a'])
  repair=p['o']['bit']==0 and p['receipt']['bit'] in (1,2) and diverge(p['o']['executed'],p['receipt']['executed'])
  assert len(proof)==32*int(repair)
  d=dict(root=p['r'],repair=repair,origin=p['o']['bit'],after=p['receipt']['bit'],all_b=0,seven=0,physical=0,reproduced=0,rank=[])
  for t,e in zip(y,proof):
   assert e['o']==t[1]
   d['reproduced']+=int(0 in e['a'])
   d['physical']+=int(bool(e['possible'] and 0 in e['a']))
   ids=e['wins'].get(0,[])
   if ids:
    best=min(np.argsort(-ss,kind='stable').tolist().index(ix) for ix in ids)+1
    d['rank'].append(best);d['all_b']+=1
    d['seven']+=int(best<=7)
    assert e['examples']
    i,j,tr=e['examples'];assert i==0 and j in ids
    actions=[(),p['a'],pool[j][1:],pool[j]]
    for ep,op in zip(tr,actions):verify_episode(ep,op)
    assert classify([(tr[k]['bit'],bytes(tr[k]['executed'])) for k in (1,0,2,3)],[actions[k] for k in (1,0,2,3)],3)=='strict'
   assert bool(ids and best<=7)==any(classify(t,Q,k)=='strict' for k in range(len(Q)))
  for arm in ('full','summary'):
   k,u=p[arm];v=u[:,9].copy();v[0]=0;v[u[:,2]<u[0,2]]=-np.inf
   assert k==v.argmax()
   d[arm]=dict(composite=len(Q[k])==2,win=sum(t[k][0]==3 for t in y),**Counter(classify(t,Q,k) for t in y))
  d['oracle']=int(any(classify(t,Q,k)=='strict' for t in y for k in range(len(Q))))
  rows.append(d)
 local=[d for d in rows if d['repair']]
 ans=dict(details=rows,n=len(rows),local=len(local),oracle_roots=sum(d['oracle'] for d in local))
 for arm in ('full','summary'):
  hist=Counter()
  for d in local:hist.update(d[arm])
  ids=[d['root'] for d in local if d[arm].get('strict')]
  ans[arm]=dict(counts=dict(hist),strict_roots=ids,all_wins=sum(d[arm]['win'] for d in rows))
 ans['effect']=sumci([(d['full']['win']-d['summary']['win'])/32 for d in local])
 ans['gates']=dict(strict=len(ans['full']['strict_roots'])>=8,increment=bool(local) and ans['effect']['mean']>0)
 return ans
def verifyblock(b,orig):
 assert b['log'][0][0]==orig and not b['log'][0][2]
 assert sum(verify_episode(v,q) for q,v,_ in b['log'])==84
 assert sum(v['bit'] not in (3,None) for _,v,_ in b['log'])==b['loss']
 assert [q for q,v,c in b['log'] if not c][-1]==b['plan']
 return sum(len(v['request']) for _,v,c in b['log'] if c)
def memory(pairs):
 rows=[];expired=[]
 for p,(ass,stable,t) in pairs:
  old=p['old'];verifyblock(p['src'],());assert p['src']['plan']==old
  assert ass.shape==(2,2,8) and stable.shape==(2,5,16) and t.shape==(2,2,16)
  keep,empty=p['paths'];fork=p['fork'];verifyblock(fork,old)
  assert all(a['log'][0]==b['log'][0] for a,b in zip(keep,empty,strict=True))
  assert np.array_equal(t[0,1],stable[0,0])
  L=[]
  for j,path in enumerate(p['paths']):
   cost=[verifyblock(b,old) for b in path]
   L.append(dict(loss=sum(b['loss'] for b in path),cost=sum(cost),future=sum(cost[1:]),win=int((stable[j]==3).sum())))
  ch=[];act=[];inc=[]
  for i,b in enumerate((keep[0],fork)):
   base=b['log'][0][1];active=base['bit']!=3 and bool(base['hits'])
   switched=b['plan']!=old
   ch.append(int(switched));act.append(int(active and switched))
   delta=int((t[i,1]==3).sum()-(t[i,0]==3).sum());inc.append(delta)
   if not switched:assert delta==0
  bad=bool(old and np.all((ass[:,0]==3).sum(1)>=4) and np.all((ass[:,1]==3).sum(1)<=2))
  r=dict(L=L,nondefault=bool(old),bad=bad,change=ch,active=act,gain=inc)
  if bad:expired.append(r)
  rows.append(r)
 totals=[{k:sum(r['L'][j][k] for r in rows) for k in L[0]} for j in (0,1)]
 effect={k:ci([(r['L'][1][k]-r['L'][0][k])*(-1 if k=='win' else 1) for r in rows],6) for k in L[0]}
 def detail(group):
  return dict(n=len(group),switches=[sum(r['change'][i] for r in group) for i in (0,1)],active=[sum(r['active'][i] for r in group) for i in (0,1)],
   gain=[sumci([r['gain'][i]/16 for r in group]) for i in (0,1)],
   reactive_gain=sumci([r['gain'][1]/16 for r in group if r['active'][1]]),
   rate=sumci([r['active'][1]-r['active'][0] for r in group]))
 a=detail(expired);g={k:effect[k]['mean']>0 for k in effect}
 g.update(stoploss=len(expired)>=8 and a['gain'][1]['mean']>0,withdrawal=len(expired)>=8 and a['rate']['mean']>0 and a['reactive_gain']['n']>0 and a['reactive_gain']['mean']>0)
 return dict(totals=totals,effect=effect,nondefault=sum(r['nondefault'] for r in rows),all=detail(rows),expired=a,gates=g,details=rows)
def paid_diagnosis(pairs):
 # Descriptive only: full and ablated trajectories diverge after the first purchase.
 table=[]
 for group,(Y,_,laws) in pairs:
  a,d=group[0],group[3]
  for j,b in enumerate(a['blocks']):
   hits=[i for i,(_,_,buy) in enumerate(b['log']) if buy]
   rev=d['blocks'][j]
   rec=dict(block=j+1,bought=int(bool(hits)),strong_buy=int(any(k[2] for k in group[1]['blocks'][j]['log'])),pressure=laws[j],before=hits[0] if hits else 0,entry=b['log'][0][1]['bit'],gain=rev['loss']-b['loss'],wins=int((Y[0,j]==3).sum()-(Y[3,j]==3).sum()),trialloss=sum(b['log'][k][1]['bit']!=3 for k in hits),steps=sum(len(b['log'][k][1]['request']) for k in hits))
   table.append(rec)
 def count(seq):
  return dict(n=len(seq),**{k:sum(u[k] for u in seq) for k in ('bought','strong_buy','gain','wins','steps','trialloss')})
 return {key:{str(v):count([u for u in table if u[key]==v]) for v in sorted(set(u[key] for u in table))} for key in ['pressure','entry','bought','before','block']}
def streams(pairs):
 rec=[]
 modes={str(m):np.zeros((6,5),int) for m in range(3)}
 for g,(Y,N,laws) in pairs:
  assert Y.shape==(6,8,16) and len(g)==6
  assert all([b['log'][0] for b in d['blocks']]==[b['log'][0] for b in g[0]['blocks']] for d in g)
  total=0
  for b in g[4]['blocks']:
   total+=b['nmem'];b['nmem']=total
  out=[metrics(z,y) for z,y in zip(g,Y)]
  assert len(set(d['opp'] for d in out))==1
  rec.append(out)
  for j,law in enumerate(laws):
   for i,r in enumerate(g):
    b=r['blocks'][j]
    use=sum(len(v['request']) for _,v,cost in b['log'] if cost)
    dep=sum(v['bit'] not in (3,None) and not cost for _,v,cost in b['log'])
    modes[str(law)][i]+=[1,b['loss'],84-use,dep,(Y[i,j]==3).sum()]
 names=['rfl','strong','masked','direct','reset','single']
 def sums(a):return {n:{k:sum(t[i][k] for t in a) for k in a[0][i]} for i,n in enumerate(names)}
 delta={name:{k:ci([(m[j][k]-m[0][k])*(-1 if k=='win' else 1) for m in rec],2 if k=='failure' else 1) for k in rec[0][0]} for j,name in enumerate(names) if j}
 c=delta['strong'];g=dict(total=c['failure']['lo']>0,ablation=delta['masked']['failure']['lo']>0,early=c['early']['mean']>0,win=c['win']['mean']>=0,rec=c['rec']['mean']>0,time=c['time']['mean']>0,paid=delta['direct']['failure']['mean']>0)
 return dict(paid_diagnosis=paid_diagnosis(pairs),modes=modes,gates=g,arms=sums(rec),rate225=sums(rec[::2]),rate400=sums(rec[1::2]),delta=delta,details=rec)

def space(pairs):
 for k,h in read('space_source.json').items():assert sha(k)==h
 xp=read('space_roots.json');check('space.lock')
 tr=raw('spacefit.pkl');params=read('space_train.json')
 assert [r['root'] for r in tr]==xp['train']
 wire=read('parity.json')
 assert [z['r'] for z in wire]==xp['wire']
 assert all(len(b['blocks'])==8 and all(sum(i[1] for i in row['ledger'])==1536 for row in b['blocks']) for b in tr)
 assert all(a['params']==params[0]['params'] and a['updates']==1000 and a['gradient']>0 for a in params)
 def inspect(jobs):
  w=[];loss=[];early=[];rel=[];top=[]
  for (a,b),(y,f) in jobs:
   assert f.shape==(2,8,4) and a['root']==b['root']
   for z in (a,b):
    assert len(z['blocks'])==8
    for block in z['blocks']:
     assert sum(u[1] for u in block['ledger'])==1536 and sum(int(v[4] is not None and not v[4][2]) for v in block['ledger'])==block['loss']
   w.append(f.sum((1,2)));ll=np.array([[m['loss'] for m in z['blocks']] for z in (a,b)])
   loss.append(ll.sum(1));early.append(ll[:,:2].sum(1))
   if not a['pts']:continue
   p=a['pts'][0];ids=p['free']
   if len(ids)<2:continue
   assert all(p['Q'][i]!=p['a'] for i in ids)
   v=np.array([p['pred'][k][ids] for k in ('pre','summary','full','strong')])
   t=y[:,ids]
   rel.append((center(v[:,None,:]-t[None,:,:])**2).mean((1,2)))
   top.append(t[:,v.argmax(1)].sum(0))
  e=np.array(rel);loss=np.array(loss);w=np.array(w)
  return dict(n=len(jobs),valid=len(rel),loss=loss.sum(0),early=np.sum(early,0),win=w.sum(0),delta=ci(loss[:,1]-loss[:,0],2),escape=ci((w[:,0]-w[:,1])/32,2),rel=e.mean(0),top=np.sum(top,0),pre=ci(e[:,0]-e[:,2],2),summary=ci(e[:,1]-e[:,2],2))
 a=inspect(pairs)
 return dict(all=a,unseen=inspect(pairs[::2]),familiar=inspect(pairs[1::2]),params=params,wire=wire,training_steps=len(tr)*12288,training_branches=sum(p['steps'] for m in tr for p in m['pts']),generalized=a['valid']>=256 and a['pre']['lo']>0 and a['summary']['lo']>0 and a['delta']['lo']>0 and a['escape']['lo']>0 and a['top'][2]>a['top'][0])
def verify(roots):
 hashes=chain('C');check('lockB.json')
 aux=read('space_roots.json')
 ids=sum(roots.values(),[])+sum(aux.values(),[])+read("extra.json")
 assert min(ids)>6981000000000007 and len(set(ids))==len(ids)
 res={}
 for k,fn in [('mechanism',mechan),('chain',chainpanel),('memory',memory),('stream',streams),('spatial',space)]:
  inp=data(k)
  keys=[(x[0]['root'] if k=='spatial' else x[0]['r'] if k=='stream' else x['r']) for x,_ in inp]
  assert keys==roots[k]
  res[k]=fn(inp)
 gates={k:all(v['gates'].values()) for k,v in res.items() if k!='spatial'}
 return dict(gates=gates,hashes=hashes,**res)
