from train546 import *
import gzip
from use546 import decide
from exclusive import descriptor
def evidence_log(h,Q,b,p):
 return [i.tolist() for i in descriptor(p[:,:15],*inputs(h,Q,'r',b))]
def init(folder):
 global models,heads,coeff
 f=Path(folder)/"heads.json"
 heads=rd(f) if f.exists() else {}
 models={a:[weights(Path(folder)/f'{j}{a}2.npz') for j in range(3)] for a in ARMS}
 coeff=rd(Path(folder)/'calibration.json')
 for a in ARMS:
  coeff[a].update(rank=rd(Path(folder)/'rank.json')[a],memory=rd(Path(folder)/'memory.json')[a])
  models[a]=(models[a],coeff[a])
 models['m']=models['c']=models['r']
def rate(a,h,Q):
 def V(H):
  p=predict(models[a][0],a,H,Q,0)
  return p[:,0] if heads[a]['selected']=='direct' else (p[:,[0,1,8]].mean(1) if a=='s' else delta(p))
 p=V(h[:1]).astype(float)
 return (p+heads[a]['alpha']*(V(h)-p)).tolist()
def rankcase(inp):
 base,i=inp
 r=root(base,14,i,True);c=W.context(r);o=W.incumbent(c)
 h=[packet(o,play(c,0,o),0)];Q,_=proposals(h)
 rec={'root':r}
 if len(Q)<4:return rec
 x,l=inputs(h,Q,'r',0)
 u=np.mean([net(w,x,l)[:,3] for w in models['r'][0]],axis=0)
 a=Q[1+int(u[1:].argmax())];h.append(packet(a,play(c,1,a),0))
 qs=[q for q in Q if q not in (o,a)]
 rec.update(A=a,Q=qs)
 for k in ARMS:
  p=predict(models[k][0],k,h,qs,0)
  v=predict(models[k][0],k,h[:1],qs,0)
  rec[k]=dict(pre_direct=v[:,0].tolist(),pre_product=(v[:,[0,1,8]].mean(1) if k=='s' else delta(v)).tolist(),direct=p[:,0].tolist(),product=(p[:,[0,1,8]].mean(1) if k=='s' else delta(p)).tolist())
 rec['Y']=[[W.roll(c,7000+t,q)['y'][2] for t in range(12)] for q in qs]
 return rec
def select_heads(folder,base):
 from rankstats546 import choose_head
 path=folder/'headfit.gz'
 with Pool(11,initializer=init,initargs=(folder,)) as p:
  writejob(p,path,rankcase,[(base,i) for i in range(384)],384)
 choices=choose_head(list(readlog(path)),base)
 put(folder/'heads.json',choices);stamp('rank selectors',choices)
def forecast(h,Q,b=0):
 return predict(models['r'][0],'r',h,Q,b)[:,[8,1,2]].tolist()
def gateview(h,Q):
 x,t=inputs(h,Q,'r',0);summary=t.copy();summary[:,:,S:]=0
 return [np.stack([net(w,x,t)[:,0],net(w,x,summary)[:,0],*net(w,x,t)[:,13:15].T],1).tolist() for w in models['r'][0]]
def mechanism(r,base,i):
 c=W.context(r);o=W.incumbent(c);v=play(c,0,o);H=[packet(o,v,0)]
 Q,log=proposals(H)
 row=dict(r=r,o=trace(H,0),pool=Q,evidence=log)
 if len(Q)<2:return row
 # choose() assumes the first element is the current plan: select nonincumbent via continuation only
 x,l=inputs(H,Q,'r',0)
 u=np.mean([net(w,x,l)[:,3] for w in models['r'][0]],axis=0)
 a=Q[1+int(u[1:].argmax())]
 z=play(c,1,a);post=H+[packet(a,z,0)]
 M,log=proposals(post)
 q=choose(models['r'],'r',post,M,0,True)
 row.update(a=trace(post,0),menu=M,proposal=log,q=q,triplet=forecast(post,M),continuation=u.tolist())
 if len(M)>1:
  p=enhanced(models['r'][0],'r',post,M,0,coeff['r'])
  row['rank_features']=evidence_log(post,M,0,p)
  row['values']=valueof(p,'r').tolist()
  row['base_rates']=p[:,[0,6,12]].tolist()
  row['challenge']=scores(p,int(nomination(p,True)),post,M,True,'r',coeff['r'])
 unseen=[j for j in Q if j not in (o,a)]
 if len(unseen)>=2:
  rep=play(c,2,a)
  preds=dict(pre=rate('r',H,unseen),full=rate('r',post,unseen),summary=rate('d',post,unseen),strong=rate('s',post,unseen),contrast_arm=rate('x',post,unseen),repeat=rate('r',H+[packet(a,rep,0)],unseen))
  for j in range(24):
   alt=root(base,23,i*24+2*(j%12)+(i%2))
   d=play(W.context(alt),10+j,a)
   if d['y']==z['y'] and d['n']==z['n'] and d['path']!=z['path']:
    donor=H+[packet(a,d,0)]
    preds['mismatch']=rate('r',donor,unseen);row.update(donor=[alt,j,trace(donor,0)]);break
  rawp=predict(models['r'][0],'r',post,unseen,0)
  row['direct']=rawp[:,0].tolist()
  row['pre_shrink']=row['direct'] if heads['r']['selected']=='direct' else delta(rawp).tolist()
  row.update(unseen=unseen,p=preds,gates=gateview(post,unseen),unseen_triplet=forecast(post,[a]+unseen)[1:])
 return row
def memory(r,base,i):
 c=W.context(r);o=W.incumbent(c)
 M,old,log,_=block(c,0,o,[],0,'r',models['r'])
 res=dict(r=r,warm=log,old=old)
 for name in ('keep','clear'):
  h=M;entries=[]
  for b in range(1,6):
   h,q,tr,_=block(c,b*10000,old,h if name=='keep' else [],b,'r',models['r'])
   entries.append([q,tr])
  res[name]=entries
 for j,k in enumerate(('stable','changed')):
  v=play(W.context(r,0,j),60000,old);h=(M+[packet(old,v,1)])[-L:]
  Q,e=proposals(h)
  res[k]=[choose(models['r'],'r',h,Q,1,True),trace(h,1),Q,e,forecast(h,Q,1)]
  pm=enhanced(models['r'][0],'r',h,Q,1,coeff['r'])
  res[k+'_features']=evidence_log(h,Q,1,pm)
  res[k+'_values']=valueof(pm,'r').tolist()
  res[k+'_base_rates']=pm[:,[0,6,12]].tolist()
  res[k+'_invalid']=reversal(pm,h,coeff['r'])
  res[k+'_nom']=int(nomination(pm,True)) if len(Q)>1 else 0
  if len(Q)>1:
   res[k+'_mem']=decide(models['r'],'r',h,Q,1,True,None)[1]
   info=scores(pm,res[k+'_nom'],h,Q,True,'r',coeff['r'])
   res[k+'_decision']=info
   res[k+'_profit']=info['profit']
  if k=='changed' and len(Q)>1:
   from scipy.special import expit,logit
   p=pm;u=res[k+'_nom']
   res['nominal_flip']=float(expit(logit(np.clip(p[u,1],1e-6,1-1e-6))+revision(p,u,h,True)@coeff['r']['flip']))
 # separate matched diagnostic; one pair per root, no extra trials admitted to policy history
 for t in range(60000,60008):
  pair=[play(W.context(r,0,z),t,old) for z in (0,1)]
  if any(v['y'][2] for v in pair):continue
  res['matched_t']=t;res['matched']=[];res['matched_menu']=[];res['matched_state']=[]
  for v in pair:
   h=(M+[packet(old,v,1)])[-L:]
   Q,_=proposals(h)
   pm=enhanced(models['r'][0],'r',h,Q,1,coeff['r'])
   res['matched_state'].append(reversal(pm,h,coeff['r']))
   res['matched_menu'].append(Q)
   res['matched'].append([choose(models['r'],'r',h,Q,1,True),trace(h,1)])
  break
 return res
def stream(r,base,i):
 shifts1=shifts(r,8,i);res=dict(root=r,shifts=shifts1)
 for tag in 'rsdmxcRSDX':
  a=tag.lower()
  h=[];log=[]
  for b,s in enumerate(shifts1):
   c=W.context(r,0,s)
   h,q,tr,_=block(c,b*10000,(q if b and tag.isupper() else W.incumbent(c)),[] if a=='c' else h,b,a,models[a])
   log.append([q,tr])
  res['carry_'+tag if tag.isupper() else tag]=log
 return res
def propose(arg):
 j,base,i=arg;r=root(base,20+j,i)
 return (mechanism,memory,stream)[j](r,base,i)
def grade(arg):
 j,row=arg;r=row['root'] if j==2 else row['r'];memo={}
 def y(q,n=16,s=0,t=0):
  k=(tuple(q),n,s,t)
  if k not in memo:
   memo[k]=[W.roll(W.context(r,0,s),1000000+t+u,tuple(q)) for u in range(n)]
  return [v['y'] for v in memo[k]]
 def difference(p,q,n,s,t):
  y(p,n,s,t);y(q,n,s,t)
  v=memo[tuple(p),n,s,t];u=memo[tuple(q),n,s,t]
  return [int(a['actions']!=b['actions']) for a,b in zip(v,u)]
 out=dict(root=r) if j==2 else dict(r=r)
 if j==0:
  if 'a' in row:out.update(a=y(row['a'][0],24),q=y(row['q'],24),D=difference(row['a'][0],row['q'],24,0,0))
  if 'challenge' in row:out['hold_menu']=[[v[2] for v in y(q,24)] for q in row['menu']]
  if 'challenge' in row:out['challenge']=[v[2] for v in y(row['menu'][row['challenge']['j']],24)]
  if 'unseen' in row:out['Y']=[[v[2] for v in y(q,24)] for q in row['unseen']]
  if 'unseen' in row:out['Du']=[difference(row['a'][0],q,24,0,0) for q in row['unseen']]
 elif j==1:
  if 'matched' in row:
   out['matched']=[[[v[2] for v in y(p,16,z,800)] for p in (row['old'],q)] for z,(q,_) in enumerate(row['matched'])]
   out['matched_screen']=[[[v[2] for v in y(p,16,z,900)] for p in menu] for z,menu in enumerate(row['matched_menu'])]
  out['evidence']=[[[v[2] for v in y(row['old'],8,s,100*b)] for s in (0,1)] for b in (0,1)]
  out['options']=[dict(screen=[v[2] for v in y(q,16,1,600)],discover=[v[2] for v in y(q,16,1,400)],confirm=[v[2] for v in y(q,16,1,200)],D=difference(row['old'],q,16,1,200)) for q in row['changed'][2]]
  out['old']=y(row['old'],16,1,200);out['changed']=y(row['changed'][0],16,1,200);out['D']=difference(row['old'],row['changed'][0],16,1,200)
 else:
  out['action_divergence']=[difference(row['r'][b][0],row['s'][b][0],16,s,100*b) for b,s in enumerate(row['shifts'])]
  for a in ('r','s','d','x','m','c','carry_R','carry_S','carry_D','carry_X'):
   out[a]=[[v[2] for v in y(q,16,row['shifts'][b],100*b)] for b,(q,tr) in enumerate(row[a])]
 return out
def readlog(path):
 with gzip.open(path,'rt') as f:
  for x in f:yield json.loads(x)
def writejob(pool,path,fn,items,n):
 with gzip.open(path,'xt',compresslevel=2) as f:
  for i,x in enumerate(pool.map(fn,items,chunksize=2),1):
   f.write(json.dumps(x,separators=(',',':'))+'\n')
   if i%256==0 or i==n:stamp(path,i)
def evaluate(out,base,sizes):
 with Pool(11,initializer=init,initargs=(out,)) as p:
  for j,n in enumerate(sizes):
   writejob(p,out/f'commit{j}.gz',propose,[(j,base,i) for i in range(n)],n)
 lock={a.name:digest(a) for a in [*sorted(out.glob('commit*.gz')),out/'terminal.json',out/'heads.json',out/'headfit.gz',out/'calibration.json',out/'rank.json',out/'memory.json',*out.glob('rank_*.npz'),*out.glob('mem_*.npy'),*sorted(out.glob('??2.npz'))]}
 put(out/'SEAL.json',lock);stamp('sealed',digest(out/'SEAL.json'))
 assert all(digest(out/k)==v for k,v in lock.items())
 put(out/'OPEN.json',dict(seal=digest(out/'SEAL.json'),time=time.time()))
 with Pool(11) as p:
  for j,n in enumerate(sizes):
   writejob(p,out/f'grade{j}.gz',grade,((j,row) for row in readlog(out/f'commit{j}.gz')),n)
