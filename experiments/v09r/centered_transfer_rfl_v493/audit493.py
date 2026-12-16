"""Independent numeric audit. No imports from the environment, model or experiment package."""
from pathlib import Path
import json,pickle,hashlib,math
import numpy as np
from scipy.stats import t
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def raw(f):return pickle.loads(Path(f).read_bytes())
def verify(f):
 d=read(f)
 for path,value in d['files'].items():assert sha(path)==value,path
 return d['time']
def interval(x,k=1):
 x=np.array(x,float);n=len(x)
 if not n:return dict(n=0,mean=None,lo=None,hi=None)
 m=float(x.mean());s=float(x.std(ddof=1)) if n>1 else None
 r=float(t.ppf(1-.025/k,n-1)*s/math.sqrt(n)) if s is not None else None
 return dict(n=n,mean=m,sd=s,lo=m-r if r is not None else None,hi=m+r if r is not None else None)
def book(row):
 steps=fail=experiences=paid=payfail=repeat=hazard=fees=0;losses=[]
 assert len(row['blocks'])==8
 for b in row['blocks']:
  n=f=c=0;last=None;duo=[];e=0;rolled=None
  for q,length,wrong,kind,y,hz,tid in b['ledger']:
   n+=length;f+=wrong;paid+=length*kind;payfail+=wrong*kind
   assert 0<length<=256 and wrong==int(y is not None and y[2]==0)
   if y is not None:experiences+=1
   else:assert n==1536 and length<256
   if kind:duo.append(tid)
   else:rolled=q
   if hz>=0:hazard+=1
   if 'zones' in b:
    hit=b['zones'][e]
    assert (hz<0)==(hit is None)
    if last and hit and wrong and max(abs(x-y0) for x,y0 in zip(last[1:],hit[1:]))<=3:repeat+=1
    last=hit if wrong else None
   e+=1
  assert not duo or len(duo)==2 and duo[0]==duo[1]
  fees+=len(duo)//2
  assert n==1536 and f==b['loss'] and b['nmem']==experiences and b['plan']==rolled
  losses.append(f);steps+=n;fail+=f
 return dict(steps=steps,fail=fail,early=sum(losses[:2]),records=experiences,probes=fees,cost=paid,trial_fail=payfail,deploy_fail=fail-payfail,hazards=hazard,repeat=repeat,worst=max(losses))
def training():
 records=[]
 for k in range(3):
  z=raw('fit%d.pkl'%k);stats=read('training%d.json'%k)
  assert [v['root'] for v in z]==manifest['fit'][[0,256,640][k]:[256,640,1024][k]]
  assert all(r['params']==238190 and r['updates']==[300,500,720][k] and r['gradient']>0 and r['gap']<1.e-4 for r in stats)
  a=np.load('r%d.npz'%k);b=np.load('s%d.npz'%k)
  assert a.files==b.files
  assert sum((a[h]==b[h]).sum() for h in a.files if h!='temp')==stats[1]['identical']
  assert sum(a[h].size for h in a.files if h!='temp')==238190
  pts=[p for row in z for p in row['pts']]
  assert all(p['y'].shape[0]==8 and p['a'] not in [p['Q'][j] for j in p['free']] for p in pts)
  assert all(len(p['losses'])==2 and np.array_equal(p['x'][:,:151],p['xpost'][:,:151]) for p in pts)
  stages={cat:sum(p['cat']==cat for p in pts) for cat in sorted(set(p['cat'] for p in pts))}
  assert all(len(set(p['cat'] for p in row['pts']))==len(row['pts']) for row in z)
  records.append(dict(stages=stages,entry=sum(p['t']==2 for p in pts),combo=sum(p['Q'][j][9]>=0 for p in pts for j in p['free']),streams=len(z),base_steps=sum(book(row)['steps'] for row in z),points=len(pts),at_least8=sum(len(p['Q'])>=8 for p in pts),untried=sum(len(p['free']) for p in pts),branch_steps=sum(p['steps'] for p in pts),training=stats))
  assert sum(g['points'] for g in records)==stats[0]['n']==stats[1]['n']
 cal=read('cal.json');assert len(cal)==128
 out={}
 for k,name in enumerate(['r','s']):
  a,b=np.array([v for row in cal for v in row[k]]).T
  def ce(t):return float(np.mean(np.logaddexp(0,a/t)-a/t*b))
  temp=float(min(np.arange(50,201)/100,key=ce))
  w=np.load(name+'.npz');old=np.load(name+'2.npz')
  assert abs(float(w['temp'])-temp)<1e-6 and all(np.array_equal(w[h],old[h]) for h in w.files if h!='temp')
  out[name]=dict(n=len(a),temperature=temp,pre=ce(1),post=ce(temp))
 return records,out
def wire():
 a,b,c,d=[read(f) for f in ('parity.json','dual.json','replay_check.json','fastcheck.json')]
 assert all([z['r'] for z in u]==manifest['wire'] for u in (a,b))
 assert all([z[0] for z in u]==manifest['wire'] for u in (c,d))
 assert all(v[g][0]>=0 for v in b for g in ('vs_a','vs_b','vs_o'))
 u=read('interactions.json')
 assert [z['r'] for z in u]==manifest['wire']
 return dict(q_replays=sum(z['n'] for z in u),early=sum(z['early'] for z in u),roots=len(a),cases=sum(u['cases'] for u in a),frames=sum(u['frames'] for u in a),dual_frames=sum(u['frames'] for u in b),replays=sum(u[1] for u in c),kernel_frames=sum(u[2] for u in d))
def point_a(rows,grades):
 costs=points=cases=0;data={};donors={};retry=0;count=0
 for row,z in zip(rows,grades,strict=True):
  book(row)
  if not row['pts']:
   assert z is None;continue
  p,=row['pts'];r=row['root'];Q=p['Q'];f=p['free']
  assert p['context'][0]==r and len(f)>=2 and len(Q)==len(set(Q))
  past={u[0] for j,b in enumerate(row['blocks']) for u in b['ledger'] if j<p['block'] or j==p['block'] and u[-1]<=p['t']}
  assert not past.intersection(Q[i] for i in f)
  assert not np.any(p['summary'][p['ix'],76:166])
  assert np.array_equal(p['pre'][p['pre'][:,75]>0][-15:],p['post'][:p['ix']])
  assert np.array_equal(p['summary'][:p['ix']],p['post'][:p['ix']])
  assert np.all(p['x'][f,146:148]==0)
  retry+=int(p['a']==Q[0])
  y=z['y'][:,f,2].astype(float);costs+=z['steps'];points+=len(f);cases+=len(y)*len(f)
  assert len(y)==8 and len(z['losses'])==4
  js=z['js'][1:];assert set(js)<=set(f) and len(set(js))==2
  l=np.mean(z['losses'],axis=0);delta=l[0]-l[1:3]
  assert np.array_equal(p['x'][:,:151],p['xpost'][:,:151])
  assert np.array_equal(p['xpost'][:,152],np.array(p['di'])>=0)
  hz=p['haz'] if p['haz']>=0 else int(p['post'][p['ix'],75]*256)-1
  assert np.array_equal(p['xpost'][:,153],(np.array(p['di'])>=0)&(np.array(p['di'])<hz))
  d={};data[r]=d
  for key,preds in p['pred'].items():
   pp=preds[f,0].astype(float);assert np.all((pp>=0)&(pp<=1))
   err=pp-y
   h_err=preds[js,1]-delta
   d[key]=dict(h_relative=float(h_err.var()),common=float((err.mean(1)**2).mean()),brier=float((err**2).mean()),relative=float(((err-err.mean(1,keepdims=True))**2).mean()),h_mse=float(((preds[js,1]-delta)**2).mean()),expected=float(pp.mean()),chosen=int(y[:,int(pp.argmax())].sum()))
   assert abs(d[key]['brier']-d[key]['common']-d[key]['relative'])<1.e-10
  move=(p['pred']['post'][f,0]-p['pred']['pre'][f,0]).astype(float)
  d.update(actual=float(y.mean()),zero=float((delta**2).mean()),h_rel_zero=float(delta.var()),shift=float(move.mean()**2),rel_move=float(move.var()),cat=p['cat'],combo=sum(Q[k][9]>=0 for k in f),width=len(f),t=p['t'])
  diff=(p['pred']['pre'][f,0]-y)**2-(p['pred']['post'][f,0]-y)**2
  shared=np.array([p['di'][k]<0 or p['di'][k]>=p['haz'] for k in f])
  receipt=p['post'][p['ix']]
  if p['haz']>=0 and receipt[74]==0 and shared.any() and not shared.all():
   d['exposed']=float(diff[:,shared].mean());d['other']=float(diff[:,~shared].mean())
  if 'donor' in p:donors[r]=p['donor']
  pre=p['pred']['pre'][f,0].argmax();post=p['pred']['post'][f,0].argmax()
  d['rescue']=int((y[:,post]>y[:,pre]).sum());d['harm']=int((y[:,post]<y[:,pre]).sum())
  d['switch']=int(pre!=post);d['retry']=p['a']==Q[0]
 pairs=[(r,s) for r,s in donors.items() if r<s]
 lookup={row['root']:row for row in rows}
 for r,s in donors.items():
  assert donors[s]==r and s!=r
  u,v=[lookup[l]['pts'][0] for l in (r,s)]
  a,b=[p['post'][p['ix']] for p in (u,v)]
  assert np.array_equal(a[72:75],b[72:75]) and int((a[75]*256-1)//64)==int((b[75]*256-1)//64)
  dup=u['post'].copy();dup[u['ix'],76:166].reshape(5,18)[:,6:13]=b[76:166].reshape(5,18)[:,6:13]
  assert np.array_equal(dup,u['mismatch'])
  cost=((u['x'][:,None,:72]-v['x'][None,:,:72])**2).sum(-1)
  cost+=100*(u['x'][:,None,145]!=v['x'][None,:,145])
  assert np.array_equal(u['xm'][:,:151],u['x'][:,:151]) and np.array_equal(u['xm'][:,151:],v['xpost'][cost.argmin(1),151:])
 def contrast(a,b,k):
  return interval([d[a][k]-d[b][k] for d in data.values()],4)
 def pair(d):return d['mismatch']['relative']-d['post']['relative']
 diffs=dict(pre=contrast('pre','post','relative'),summary=contrast('summary','post','relative'),mismatch=interval([.5*(pair(data[r])+pair(data[s])) for r,s in pairs],4),horizon=contrast('pre','post','h_relative'))
 select=interval([d['exposed']-d['other'] for d in data.values() if 'exposed' in d])
 totals={k:sum(d[k] for d in data.values()) for k in ('switch','rescue','harm')}
 gates=dict(coverage=len(data)>=128 and len(pairs)>=64,**{k:v['lo'] is not None and v['lo']>0 for k,v in diffs.items()},net=totals['rescue']>totals['harm'])
 scores={k:{v:float(np.mean([d[k][v] for d in data.values() if k in d])) for v in ['brier','common','relative','h_relative','h_mse','expected','chosen']} for k in ['pre','post','summary','mismatch','permute','ordinary_pre','ordinary_post']}
 def mean(v):return float(np.mean([d[v] for d in data.values()]))
 def subset(v):
  def avg(key):return float(np.mean([d[key]['relative'] for d in v]))
  return dict(n=len(v),gain=avg('pre')-avg('post'),net=sum(d['rescue']-d['harm'] for d in v))
 strata={cat:subset([d for d in data.values() if d['cat']==cat]) for cat in sorted({d['cat'] for d in data.values()})}
 decomp={k:scores['pre'][k]-scores['post'][k] for k in ('common','relative','brier')}
 decomp.update(rel_move=mean('rel_move'),shift=mean('shift'))
 return dict(top_effect=interval([(d['rescue']-d['harm'])/8 for d in data.values()]),absolute=contrast('pre','post','brier'),decomp=decomp,stages=strata,combo=sum(d['combo'] for d in data.values()),entry=sum(d['t']==2 for d in data.values()),relative_zero=mean('h_rel_zero'),matched_full=float(np.mean([data[k]['post']['relative'] for k in donors])),top1={k:sum(d[k]['chosen'] for d in data.values() if k in d) for k in scores},permute=contrast('permute','post','relative'),gates=gates,n=len(data),pairs=len(pairs),retry=retry,untried=points,tapes=cases,steps=costs,scores=scores,actual=mean('actual'),h_zero=mean('zero'),effect=diffs,selectivity=select,**totals,details=data)
def point_b(rows,grades):
 z={a:[] for a in ('full','masked','strong')}
 for row,scores in zip(rows,grades,strict=True):
  assert [p['name'] for p in row]==['r','r','s']
  for k,p,s in zip(z,row,scores,strict=True):
   a=book(p);assert len(s)==8
   m=np.array(s);assert m.shape==(8,5) and np.isin(m,[0,1]).all()
   escapes=m[:,1:].sum(1);a.update(esc=int(escapes.sum()),hard=int(escapes@m[:,0]),time=1536*next((j for j in range(3,9) if min(escapes[j-3:j])>=2),8))
   z[k].append(a)
 stats={k:{h:sum(d[h] for d in rows) for h in rows[0]} for k,rows in z.items()}
 diff={k:{j:interval([(a[j]-b[j])*(1 if j not in ('esc','hard') else -1) for a,b in zip(z[k],z['full'])],2 if j=='fail' else 1) for j in z[k][0]} for k in ('strong','masked')}
 gates={k:v['fail']['lo']>0 for k,v in diff.items()}
 gates['esc']=all(v['esc']['mean']>=0 for v in diff.values())
 gates['repeat']=diff['strong']['repeat']['mean']>0
 return dict(gates=gates,totals=stats,effect=diff)
def pilot():
 rows=raw('snr.pkl');z=read('snr.json')
 assert [row['root'] for row in rows]==manifest['snr']
 ps=[p for row in rows for p in row['pts']];assert len(ps)==z['n']
 for key in ('direct','pair','relative','escape'):
  xs=[]
  for p in ps:
   a=np.asarray(p['losses'],float)
   if key=='direct':xs.extend((a[:,0:1]-a[:,1:3]).T)
   if key=='pair' and a.shape[1]==5:xs.extend((a[:,0:1]-a[:,3:]).T)
   if key=='relative':xs.append(a[:,1]-a[:,2])
   if key=='escape':xs.append(-np.diff(p['y'][:,p['js'][1:],2],axis=1)[:,0])
  x=np.array(xs,float)
  assert len(xs)==z[key]['n'] and x.shape[1]==8
  noise=np.var(x,axis=1,ddof=1).mean()
  sig=max(0,np.var(x.mean(1),ddof=1)-noise/8)
  rel=sig/max(1.e-9,sig+noise/(8 if key=='escape' else 2))
  assert np.allclose([noise,sig,rel],[z[key][k] for k in ('noise','signal','reliability')])
  if key in ('direct','pair'):assert abs(z[key]['weight']-max(.02,rel)/max(1,sig+noise/2))<1.e-8
 assert z['contrast']==z['escape']['reliability']
 z['steps']=sum(book(row)['steps'] for row in rows)+sum(p['steps'] for p in ps)
 return z
def chain(tag,t0):
 a=verify(tag+'.seal');b=read(tag+'.open');c=verify(tag+'.finish')
 assert t0<a<=b['time']<c and b['seal']==sha(tag+'.seal')
 return c
def save(f,row):
 txt=json.dumps(row,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.item())
 if Path(f).exists():assert read(f)==json.loads(txt)
 else:Path(f).open('x',encoding='utf8').write(txt)
def main():
 global manifest
 lock=verify('lock.json');end=chain('a',lock)
 manifest=read('roots.json')
 allr=[r for g in manifest.values() for r in g]
 assert len(allr)==len(set(allr)) and min(allr)>6360000000000511
 for f,v in read('source.json').items():assert sha(Path('../evidence_transfer_rfl_v492')/f)==v
 stats,cal=training()
 a=raw('a.plan');assert [p['root'] for p in a]==manifest['transfer']
 va=point_a(a,raw('a.grade'))
 va['gates']['train_size']=sum(z['points'] for z in stats)>=512
 ok=all(va['gates'].values())
 save('gate_a.json',{'pass':ok,'effects':va['effect'],'stamp':sha('a.finish')})
 vb=None;tags=['a']
 if ok:
  if not Path('b.finish').exists():
   print('VERIFIED ADVANCE_0B');return
  chain('b',end);tags.append('b')
  b=raw('b.plan')
  assert all([g['root'] for g in row]==[r]*3 for row,r in zip(b,manifest['ab'],strict=True))
  vb=point_b(b,raw('b.grade'));ok=all(vb['gates'].values())
 else:assert not Path('b.plan').exists()
 report=dict(audit='VERIFIED',decision='ADVANCE_0C' if ok else 'STOP_CORE',wire=wire(),snr=pilot(),training=stats,calibration=cal,A=va,B=vb,hashes={f:sha(f) for f in ['audit493.py','lock.json','gate_a.json']+[j+'.'+k for j in tags for k in ('seal','open','finish')]})
 save('RESULTS.json',report)
 print('VERIFIED',report['decision'],sha('RESULTS.json'))
if __name__=='__main__':main()
