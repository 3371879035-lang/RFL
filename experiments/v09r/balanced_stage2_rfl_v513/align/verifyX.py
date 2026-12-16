"""Raw account reconstruction only. No network, learner or simulator imports."""
from audit513 import *
from verifyA import traincheck,compare,budget,verify_episode
from verifyCV import verify_cv
from verifyPost import audit_post,confirm
from verifyT import select7,mixcheck
import os
def fixed_eval(ref,plan,grade,coef,coverage):
 if ref['o']['bit']!=0 or ref['v']['bit'] not in (1,2) or ref['o']['executed']==ref['v']['executed']:
  assert plan is None and grade is None
  return None
 root=ref['r'];a=ref['a'];v=ref['v']
 assert root==plan['r']
 pool=plan['pool'];cells=plan['cells'];Q,tapes=grade
 assert Q==list(dict.fromkeys(q for c in cells.values() for q in c['menu'])) and len(tapes)==32
 bits=np.array([[x[0] for x in t] for t in tapes])
 assert bits.shape==(32,len(Q)) and np.isin(bits,[0,1,2,3]).all()
 wins=(bits==3).sum(0)
 def n(q):return int(wins[Q.index(q)])
 def strict(q):
  if len(q)!=2:return 0
  ii=[Q.index(k) for k in ((),a,q[1:],q)]
  def changed(x,y):return any(g!=b for g,b in zip(x,y))
  total=0
  for tape in tapes:
   o,h,b,ab=[tape[i] for i in ii]
   if o[0]==0 and h[0] in (1,2) and b[0] in (1,2) and ab[0]==3 and all(changed(x[1],y[1]) for x,y in [(o,h),(o,b),(ab,h),(ab,b)]):total+=1
  return total
 Y={'A':n(a)};P={};nom={};picks={};S={};D={};opp={}
 for row in 'rs':
  ids=select7(v,pool,plan['scores'][row],coverage[str(v['bit'])])[0]
  assert ids==plan['slots'][row] and len(set(ids))==7
  M=[a,()]+[q for j in ids for q in (pool[j][1:],pool[j])]
  opp[row]=[max(n(q) for q in M),int(any(strict(q) for q in M))]
  for col in ('rsd' if row=='r' else 'rs'):
   k=row+col;c=cells[k]
   assert c['menu']==M
   j=confirm(c,c['raw'],M,v['bit'],coef[col])
   chosen=M[c['pick']]
   picks[k]=chosen
   nom[k]=M[j]
   Y[k]=n(chosen);P[k]=n(M[j]);S[k]=strict(chosen)
   prob=1/(1+np.exp(-np.clip(c['raw'].astype(float),-30,30)))
   D[k]={q:float(x) for q,x in zip(M,prob[:,5]-prob[:,6])}
 R=cells['rr']['menu'];U=cells['ss']['menu']
 common=[q for q in R[2:] if q in U]
 # Same operation, two menu sources. The ordinal may change.
 shifts={};missing={}
 for col in 'rs':
  k,l='r'+col,'s'+col
  shifts[col]=[(R.index(q)==U.index(q),D[l][q]-D[k][q]) for q in common]
  missing[col]=('absent' if picks[l] not in R else 'same' if picks[l]==picks[k] else 'present')
 q=picks['ss']
 record=dict(root=root,axis=v['bit'],wins=Y,nom=P,strict=S,oracle=opp,missing=missing,
     rank_r_of_ss=None if q not in R or q==a else 1+sum(D['rr'][p]>D['rr'][q] for p in R[1:]),
     example=q if q not in R and n(q)>n(a) else None,
     overlap=len(common)//2,nom_diff=nom['sr']!=nom['rr'],ordinary_nom_diff=nom['ss']!=nom['rs'])
 return record,shifts

def aggregate(records):
 cases=[v[0] for v in records]
 def vec(k,field='wins'):return np.array([r[field][k] for r in cases])
 def diff(i,j,f='wins'):
  delta=vec(i,f)-vec(j,f)
  return dict(net=int(delta.sum()),ci=ci(delta/32))
 def group(col,g):
  select=[r for r in cases if r['missing'][col]==g]
  return dict(roots=len(select),net=sum(r['wins']['s'+col]-r['wins']['r'+col] for r in select))
 def shifts(col,t):
  pairs=[(same,abs(v)) for r,d in records for same,v in d[col] if t=='all' or (t=='same')==same]
  z=np.array([v for _,v in pairs])
  return dict(n=len(z),mean=float(z.mean()),max=float(z.max()),p95=float(np.quantile(z,.95))) if len(z) else dict(n=0)
 contrasts={i+'-'+j:diff(i,j) for i,j in [('rr','A'),('rr','rd'),('rr','ss'),('rr','sr'),('rr','rs'),('rs','ss'),('sr','ss')]}
 return dict(local=len(cases),wins={k:int(vec(k).sum()) for k in cases[0]['wins']},
    nomination={k:int(vec(k,'nom').sum()) for k in cases[0]['nom']},
    strict={k:[int((vec(k,'strict')>0).sum()),int(vec(k,'strict').sum())] for k in cases[0]['strict']},
    contrasts=contrasts,oracle={k:np.sum([r['oracle'][k] for r in cases],axis=0) for k in 'rs'},
    missing={k:{t:group(k,t) for t in ['absent','present','same']} for k in 'rs'},
    shifts={k:{t:shifts(k,t) for t in ['all','same','moved']} for k in 'rs'},
    overlap=np.bincount([r['overlap'] for r in cases],minlength=8),
    interaction=ci((vec('rr')-vec('sr')-vec('rs')+vec('ss'))/32),rows=cases)
def first(h):
 assert verify_episode(h['o'],())
 if h['o']['bit']==0:
  assert h['a']==h['opts'][h['scores'].argmax()]
  verify_episode(h['v'],h['a'])
def eval_variant(m,variant,common):
 check('fit.lock')
 assert sha('active/post.npz')==sha('post.npz')
 for name in ['roots.json','fit0.pkl','fit1.pkl','fit2.pkl','mix.plan','mix.grade','cv.plan','cv.grade','coverage.json','control_training2.json','support.pkl','split.pkl']:
  assert sha(name)==sha('../'+name),name
 for name in read('../lockE.json')['files']:
  assert sha(name)==sha('../'+name),name
 assert all(v['align']==(variant=='align') and v['seed']==501 for v in read('training2.json'))
 cv=verify_cv();tr=traincheck(m);mix=mixcheck(m);post=audit_post(m)
 co=np.load('active/post.npz')
 plans=raw('x.menu');labels=raw('x.menu.grade')
 coverage=read('coverage.json')['table'];fixed=[];auto=[]
 for r,f,(u,p,q),(g,h) in zip(m['cross'],common,plans,labels,strict=True):
  first(f);first(u)
  assert r==f['r']==u['r'] and f['o']==u['o']
  if variant=='base':assert f.get('a')==u.get('a')
  if f.get('a')==u.get('a'):assert f.get('v')==u.get('v')
  a=fixed_eval(f,p,g,co,coverage)
  b=fixed_eval(u,q,h,co,coverage)
  if a:fixed.append(a)
  if b:auto.append(b)
 del plans,labels
 trans=[];flow=[]
 for i,h,v in zip(m['xu'],raw('x.transfer'),raw('x.transfer.grade'),strict=True):
  assert i==h['r'];trans.append(compare(h,v)['scores'])
 transfer={}
 for k in ('Pre','Summary','Mismatch','StrongFull'):
  sub=[v for v in trans if k in v]
  plus=[v['Full']['top']-v[k]['top'] for v in sub]
  transfer[k]=dict(gain=sum(plus),first=ci(np.array(plus)/24),relative=ci([v[k]['relative']-v['Full']['relative'] for v in sub]))
 for i,x in zip(m['xf'],raw('x.flow'),strict=True):
  assert [(v['r'],v['name'],v['ab']) for v in x]==[(i,'r','full'),(i,'s','full')]
  assert [b['log'][0] for b in x[0]['blocks']]==[b['log'][0] for b in x[1]['blocks']]
  pair=[budget(v) for v in x];assert not any(a[2] or a[3] for a in pair)
  flow.append([v[1] for v in pair])
 flow=np.array(flow)
 stats=dict(total=flow.sum((0,2)),early=flow[:,:,:2].sum((0,2)),blocks=flow.sum(0),effect=ci((flow[:,1]-flow[:,0]).sum(1)))
 return dict(train=tr,cv=cv,post=post,mixture=mix,transfer=transfer,flow=stats,fixed=aggregate(fixed),auto=aggregate(auto))

def verify(m):
 hashes=chain('X');root=Path.cwd()
 assert check('parallel.lock')<check('pair.lock')<check('lockX.json')
 hashes['pair.lock']=sha('pair.lock')
 hashes['parallel.lock']=sha('parallel.lock')
 common=raw('base/shared.pkl')
 result={};criteria={}
 for variant in ['base','align']:
  os.chdir(root/variant)
  try:d=eval_variant(m,variant,common)
  finally:os.chdir(root)
  result[variant]=d
  valid=criteria[variant]={'relative':all(t['relative']['lo']>0 for t in d['transfer'].values()),
   'top':all(t['gain']>0 for t in d['transfer'].values()),'flow':d['flow']['effect']['lo']>0}
  for tag in ['fixed','auto']:
   for k in ['A','rd','ss']:valid[tag+'-'+k]=d[tag]['wins']['rr']>d[tag]['wins'][k]
 base,align=[result[k]['fixed'] for k in ['base','align']]
 assert [v['root'] for v in base['rows']]==[v['root'] for v in align['rows']]
 def ng(t):return t['nomination']['rr']-t['nomination']['rs']
 criteria['align'].update(nom=ng(align)>=0,nom_vs_base=ng(align)>=ng(base),
  retrieval=align['contrasts']['rr-sr']['net']>=base['contrasts']['rr-sr']['net'],
  yield_vs_base=align['wins']['rr']>=base['wins']['rr'])
 eligible=[k for k in criteria if all(criteria[k].values())]
 pick=max(eligible,key=lambda k:result[k]['fixed']['wins']['rr']) if eligible else None
 effects={}
 for k in ['rr','rs','sr','ss','rd']:
  a=np.array([j['wins'][k]-i['wins'][k] for i,j in zip(base['rows'],align['rows'],strict=True)])
  effects[k]=dict(net=int(a.sum()),effect=ci(a/32))
 out=dict(hashes=hashes,configs=result,criteria=criteria,selected=pick,paired=effects,gates=dict(eligible=bool(eligible)))
 # Only the chosen branch has downstream evaluation files. Follow that immutable workspace.
 if (root/'choice.json').exists():
  assert read('choice.json')['selected']==pick and pick
  assert sha('gateX.json')==sha(root/pick/'gateX.json')
  os.chdir(root/pick)
 return out
