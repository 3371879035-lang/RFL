"""Admission only on public repair. No use of future labels before seal."""
from panels491 import *
def recovery(st,c,check):
 # Independent diagnostic only, never feed its outcomes to the primary submission.
 tag=check['diagnostic']
 if not tag or tag['first']>=0:return []
 s=copy.deepcopy(st);i=check['i'];parent=s['parent'][i];q=s['qs'][i]
 log=[]
 for t in (21,23,25):
  # New, publicly observed example of A, in a new independent episode.
  z=roll(c,t,s['qs'][parent],receipt=True)
  obs=encode(s['v'],z,s['qs'][parent]);obs['hit']=int(divergence(z,[s['qs'][0]])[0][0]>=0)
  events=reopen(s,parent,z);ingest(s,parent,obs);s['ref']=parent
  event=next(r for r in events if r[0]==i)
  d=choose(s,H);off=offers(s,d,H,'live')
  k=off['candidate'] if off and off['value'][2]>0 else d['best']
  # Hold current opportunity and legal programs fixed, remove reactivation only.
  shadow=copy.deepcopy(s);shadow['available'].pop(i,None);shadow['awake'].discard(i)
  rebuilt=[k for k,u in s['origin'].items() if u==i and k in s['awake']]
  for ix in rebuilt:shadow['available'].pop(ix,None);shadow['awake'].discard(ix)
  alt=choose(shadow,H);other=offers(shadow,alt,H,'live')
  k0=other['candidate'] if other and other['value'][2]>0 else alt['best']
  u=roll(c,t+1,s['qs'][k],receipt=True)
  f=encode(s['v'],u,s['qs'][k]);f['hit']=int(divergence(u,[s['qs'][0]])[0][0]>=0)
  ev=diagnostic(s,k,u,f);ingest(s,k,f)
  if not f.get('censored'):s['ref']=k
  log.append(dict(rebound=[(ix,s['qs'][ix],s['di'][ix],s['future'][ix],next(u[1] for u in events if u[0]==ix) if any(u[0]==ix for u in events) else s['di'][ix][0]) for ix in rebuilt],future=s['future'].get(i),t=t,parent=parent,e=event,n=z['n'],trial=u['n'],failed=2-sum([u['y'][2],z['y'][2]]),
      pick=k,control=k0,best=d['best'],other=alt['best'],offer=off,control_offer=other,diag=ev,escape=u['y'][2]))
  if i not in s['pending'] or (k in rebuilt and ev and ev['first']>=0):break
 return log
def admit(r):
 c=context(r);q=incumbent(c);v=roll(c,0,q,receipt=True);ev=hazard(v)
 z=dict(r=r,entry=trim(v),site=ev,ok=False)
 if not ev or v['y'][2]:return z
 p=prepare(r);a=p['truth'];z.update(observed=a,first=p['first_div'],trial=p['trial'])
 if not (p['first_div'][0]>=0 and not a['y'][2] and a['at']<0 and a['n']>ev[0]+8):return z
 s=init(p['v'],p['qs'],'rfl',blank(),read('linear.json')['rfl'],p['groups'])
 ingest(s,0,p['pre']);s['ref']=p['i'];ingest(s,p['i'],p['ans'])
 selected=extend(s,p['i'],(p['post'],p['extra']))
 check=verify_once(s,c);d=check['after'];universe=list(p['extra'])
 index={a:i for i,a in enumerate(universe)}
 return dict(z,ok=True,recovery=recovery(s,c,check),check=check,menu=s['qs'],factors=s.get("factor_record",[]),base=q,all=universe,kept=[index[u] for u in selected],choice=index.get(d['q'],-1),deploy=d['q'],proposal=d['probs'],pre=p['key'],receipt=digest(p['ans']))
def raw_runner(c,t):
 w,start=initial(c);a=np.zeros((256,40),'i');u=W.rng_for(seed(c[0],c[1],t),'innovations').random(w.uniform.shape)
 args=[*(v.ctypes.data for v in [w.roads,w.index,w.coords,w.neighbor,w.distances]),len(w.coords),int(w.mode),start.ctypes.data,u.ctypes.data,base(c)[0]]
 def act(q):
  q=compile_plan(q);a.fill(0);ed=np.asarray(q[4:],dtype='i')
  n=kernel(*args,*q[:4],256,a.ctypes.data,ed.ctypes.data,None)
  return not bool(a[n-1,34])
 return act
def grade_chain(x):
 c=context(x['r']);o=tuple(x['base']);a=tuple(x['trial']);site=x['site'];res=[]
 def delta(u,v):return next((k for k,(s,t) in enumerate(zip(u['actions'],v['actions'])) if s!=t),-1)
 def bypass(u):return min(site_dist(xy,site[1:]) for xy in u['path'])>3
 for t in range(701,705):
  O=roll(c,t,o,receipt=True);A=roll(c,t,a,receipt=True);ot=localtime(O,site);at=localtime(A,site)
  ok=not O['y'][2] and ot>=0 and not A['y'][2] and delta(A,O)>=0 and at<0 and A['n']>ot+8
  row=dict(ot=ot,at=at,O=trim(O),A=trim(A),da=delta(A,O),fix=bool(ok),tested=0,wins=[])
  if x['kept']:
   q=x['all'][x['kept'][0]];b=roll(c,t,single_b(o,q));ab=roll(c,t,q)
   fire=int(delta(b,O)>=0);dual=int(min(delta(ab,A),delta(ab,b))>=0)
   comp=int(ab['y'][2] and not b['y'][2] and not A['y'][2])
   row['outcomes']=[int(ok),fire,dual,comp,int(ok and fire and dual and comp)]
  if ok:
   # B, AB geometry is needed only for AB successes. No candidate searches affect future actions.
   fast=raw_runner(c,t);assert not fast(a) and not fast(o)
   for i,q in enumerate(x['all']):
    row['tested']+=1
    if fast(q):
     U=roll(c,t,q);assert U['y'][2]
     B=roll(c,t,single_b(o,q))
     row['wins'].append([i,B['y'][2],delta(B,O),delta(U,A),delta(U,B),int(bypass(U)),int(bypass(B))])
  res.append(row)
 return dict(r=x['r'],mode=int(initial(c)[0].mode),rows=res)