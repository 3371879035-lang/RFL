"""Independent data-only pilot audit. No simulator, network or policy imports."""
from pathlib import Path
import json,pickle,hashlib
import numpy as np
from scipy.stats import t
def js(f):return json.loads(Path(f).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def pk(f):return pickle.loads(Path(f+'.pkl').read_bytes())
def dump(obj):return json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=1,default=lambda v:v.item())
def locks(extra=()):
 for f in ('LOCK.json','FROZEN.json',*extra):
  for k,v in js(f).items():assert sha(k)==v,k
 for k,v in js('before.json').items():
  n,f=k.split('/')
  assert sha(next(Path('..').glob('*v'+n))/f)==v
 if Path('after.json').exists():assert js('after.json')==js('before.json')
def ci(a):
 a=np.array(a,float);m=a.mean();n=len(a);b=t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n)
 return dict(n=n,total=a.sum(),mean=m,lo=m-b,hi=m+b,wtl=[sum(a>0),sum(a==0),sum(a<0)])
def base(g):return 22610000000000000+10**9*g
def margin(rows):
 records=[]
 for a in rows:
  j=a['j'];y=a['y'];n=len(a['Q'])
  assert 1<n<=8 and y.shape==(n,24) and np.isin(y,[0,1]).all() and j==np.argmax(a['d'][1:])+1
  assert a['reps'].shape==(3,n)
  records.append([a['i'],a['d'][j],a['reps'][:,j].std(ddof=1),sum(y[j].astype(int)-y[0]),sum(y[j]>y[0]),sum(y[j]<y[0]),j==a['Q'].index(a['o']) if a['o'] in a['Q'] else 0])
 return np.array(records)
def bcheck():
 d=pk('bt');assert all(a['r']==base(11)+2*a['i']+1 and 0<=a['i']<6144 for a in d)
 z=margin(d);i=z[:,0].astype(int);assert len(set(i))==len(i)
 hold=i%5==4;f=i//5%4;res=js('margin.json');total=0
 for k in range(5):
  test=hold if k==4 else ~hold&(f==k)
  best=-np.inf
  for l in [0,.25,.5,1,2]:
   for h in range(31):
    v=np.where((z[:,1]>0)&(z[:,1]<=l*z[:,2]+h/1000),-z[:,3],0)
    a=v[~hold&~test];score=a.sum()-a.std(ddof=1)*np.sqrt(len(a))
    if score>best:best=score;rule=[l,h/1000];net=v[test].sum()
  item=res['folds'][k]
  assert item['rule']==rule and item['net']==net and item['n']==test.sum()
  if k!=4:total+=net
 assert total==res['oof'] and net==res['reserve'] and res['enable']==bool(total>0 and net>0) and res['rule']==rule
 return res
def acheck(second=False):
 tr=pk('art' if second else 'at');assert len(tr)==(1536 if second else 3072)
 if second:
  n=0
  for j,((r,data),checks) in enumerate(pk('artfull')):
   assert r==base(14)+2*j+1 and tr[j][0]==r and len(tr[j][1])==len(data)
   assert len(checks)==sum(v[0]=='go' and v[2] for v in data)
   for pos,u,c in checks:
    a=data[pos];assert a[0]=='go' and a[2] and a[3][u][0]==2*c and a[3]==tr[j][1][pos][3]
    n+=1
  assert n>0
 for task,a in js('regate.json' if second else 'gate.json').items():
  p=len(a['w']);M=np.eye(p)*4;v=np.zeros(p);N=D=0
  xx=[];yy=[];ww=[];ff=[]
  for i,(r,ls) in enumerate(tr):
   assert r==base(14 if second else 10)+2*i+1
   sub=[u for u in ls if u[0]==task]
   for _,x,d,y in sub:
    assert d or y==[[0,0],[0,0]]
    val=(y[0][0]-y[1][0])/2 if task=='go' else (y[1][1]-y[0][1])/16
    M+=np.outer(x,x)/len(sub);v+=x*val/len(sub);N+=1;D+=int(d)
    xx.append(x);yy.append(val);ww.append(1/len(sub));ff.append(i//2%5==4)
  assert np.allclose(np.linalg.solve(M,v),a['w']) and N==a['n'] and D==a['diff']
  x,y,w,h=map(np.array,[xx,yy,ww,ff]);b=x[~h].T*w[~h]
  hat=x@np.linalg.solve(b@x[~h]+4*np.eye(p),b@y[~h])
  assert abs((hat[h]>0)@(w[h]*y[h])-a['learn_gain'])<1e-7
def bmetrics(vals,active,alt):
 i,d,s,y,u,b,o=vals.T
 out={}
 for name,sub in [('all',i>=0),('seen',i%2==1),('unseen',i%2==0)]:
  ix=np.flatnonzero(sub);m=active[ix]
  def perf2(a):
   return dict(accept=int(a.sum()),pred=24*d[ix][a].sum(),rescued=u[ix][a].sum(),broken=b[ix][a].sum(),gain=ci(y[ix]*a))
  out[name]=dict(n=len(ix),direct=perf2(np.ones(len(ix),bool)),risk_vs_sign=ci(y[ix]*(alt[ix].astype(int)-(d[ix]>0))),sign=perf2(d[ix]>0),risk=perf2(alt[ix]),actual=perf2(m),vs_sign=ci(y[ix]*(m.astype(int)-(d[ix]>0))))
 out['quartiles']=[dict(n=len(ix),pred=24*d[ix].sum(),direct=y[ix].sum(),sign=y[ix][d[ix]>0].sum(),risk=y[ix][alt[ix]].sum(),actual=y[ix][active[ix]].sum(),mean_sigma=s[ix].mean()) for ix in np.array_split(np.argsort(d,kind='stable'),4)]
 out['pass']=bool(out['all']['vs_sign']['total']>0 and all(out[k]['actual']['gain']['total']>0 for k in ('seen','unseen')))
 return out
def verifyB(f='bv',g=21):
 a=pk(f);assert len(set(i['r'] for i in a))==len(a) and all(i['r']==base(g)+i['i'] and 0<=i['i']<1024 for i in a)
 z=margin(a);m=bcheck();l,h=m['rule'];alt=z[:,1]>l*z[:,2]+h
 return bmetrics(z,alt if m['enable'] else z[:,1]>0,alt)
modes=('clear','heur','learn','plus')
def mem(a):
 ans=[]
 for m in modes:
  l=a[m];assert len(l['caps'])==5 and len(l['y'])==16
  assert l['caps']==[sum(u[2]==0 for u in block) for block in l['logs']]
  assert np.isin(l['y'],[0,1]).all()
  ans.append((sum(l['caps']),sum(l['y'])-sum(a['y'])))
 return ans
def stream(a):
 ans=[]
 for m in modes:
  ls=a[m];assert len(ls)==8 and len(a['shifts'])==8
  fail=[];esc=[];repeat=0
  for f,l,y in ls:
   assert len(y)==16 and np.isin(y,[0,1]).all()
   fail.append(sum(v[2]==0 for v in l));esc.append(sum(y))
   if not l[0][2]:repeat+=sum(not v[2] and v[0]==l[0][0] for v in l[1:])
  speed=next((j+1 for j in range(2,8) if min(esc[j-2:j+1])>=8),9)
  shift=np.diff(a['shifts'])!=0
  ans.append([sum(fail),sum(esc),sum(fail[:2]),speed*1024,repeat,sum(np.array(fail[1:])[~shift]),sum(np.array(fail[1:])[shift])])
 return ans
def verifyA(f='av',g=20,s='sv',j=22):
 rows=pk(f);st=pk(s)
 assert [a['r'] for a in rows]==list(range(base(g),base(g)+512))
 assert [a['r'] for a in st]==list(range(base(j),base(j)+256))
 strict=np.array([all(p>=4 and q<=2 for p,q in a['screen']) for a in rows])
 z=np.array([mem(a) for a in rows]);t=np.array([stream(a) for a in st])
 out={'modes':modes,'fields':['captures','escape','early','speed','same','stable','switch']}
 for name,k in [('all',slice(None)),('seen',slice(1,None,2)),('unseen',slice(0,None,2))]:
  u=z[k,:,0];v=z[k][strict[k],:,1];w=t[k]
  out[name]=dict(n=len(u),captures=u.sum(0).tolist(),strict=len(v),recovery=v.sum(0).tolist(),stream=w.sum(0).tolist(),
    comparisons={m:dict(stable=ci(u[:,l]-u[:,2]),restore=ci(v[:,2]-v[:,l]),stream=ci(w[:,l,0]-w[:,2,0]),escape=ci(w[:,2,1]-w[:,l,1])) for l,m in enumerate(modes) if l!=2})
 rec=[v for a in rows for v in a['learn']['rec']];assert all(v[4]<=8 for v in rec)
 out['same_menu']={k:dict(n=len(s),admit=sum(int(v[1]) for v in s),changed=sum(int(v[2]) for v in s)) for k in ('go','one','end') for s in [[v for v in rec if v[0]==k]]}
 out['per_encounter']={m:np.subtract([a['clear']['caps'] for a in rows],[a[m]['caps'] for a in rows]).sum(0).tolist() for m in modes}
 valid_rows=[a for a,k in zip(rows,strict) if k]
 out['one_step']={}
 for m in modes:
  change=np.array([a[m]['Q']!=a['clear']['Q'] for a in valid_rows])
  gain=np.array([np.subtract(a[m]['y'],a['y']) for a in valid_rows])
  d=np.array([np.subtract(a[m]['y'],a['clear']['y']) for a in valid_rows])
  assert (d[~change]==0).all()
  out['one_step'][m]=dict(diff_clear=change.sum(),different_outcome_roots=np.any(d!=0,axis=1).sum(),net_changed_roots=(d.sum(1)!=0).sum(),changed_old=sum(a[m]['Q']!=a['old'] for a in valid_rows),rescues=(gain>0).sum(),breaks=(gain<0).sum())
 out['shadow_restore']=sum(sum(a['shadow'])-sum(a['y']) for a,h in zip(rows,strict) if h)
 a=out['all'];c=a['comparisons'];gain=a['recovery'];stream_sum=np.array(a['stream'])
 out['gates']=dict(stable=c['clear']['stable']['lo']>0,strata=all(out[m]['comparisons']['clear']['stable']['total']>0 for m in ('seen','unseen')),heur=c['heur']['stable']['total']>0,restore=gain[2]>0 and gain[2]>=max(gain[:2]),captures=stream_sum[2,0]<=min(stream_sum[:2,0]),escape=stream_sum[2,1]>=max(stream_sum[:2,1]))
 out['pass']=all(out['gates'].values())
 return out
def confirmB():
 tr=pk('brt');ev=pk('brv')
 for data,g,n in ((tr,13,6144),(ev,32,1024)):
  assert len(set(a['r'] for a in data))==len(data)
  assert all(0<=a['i']<n and a['r']==base(g)+(2*a['i']+1 if g==13 else a['i']) for a in data)
 m=js('reMargin.json');assert m['rule']==js('margin.json')['rule']
 l,h=m['rule'];i,d,s,y,*_=margin(tr).T
 bad=(d>0)&(d<=l*s+h);save=-y*bad;reserve=i%5==4;fold=(i//5)%4
 net=0
 for k in range(5):
  test=reserve if k==4 else (~reserve)&(fold==k)
  u=save[~reserve&~test];chosen=u.sum()>np.sqrt(len(u)*u.var(ddof=1))
  v=save[test].sum();active=v if chosen else 0
  assert m['folds'][k]==dict(n=test.sum(),chosen=chosen,net=active,shadow=v)
  if k<4:net+=active
 assert m['oof']==net and m['reserve']==active and m['enable']==bool(chosen and net>0 and active>0)
 z=margin(ev);alt=z[:,1]>h+l*z[:,2]
 return bmetrics(z,alt if m['enable'] else z[:,1]>0,alt)
def prior_delta():
 rows=pk('arv');st=pk('srv')
 def calc(a,index):
  b=dict(a,learn=a['prior'])
  return index(b)[2],index(a)[2]
 z=np.array([calc(a,mem) for a in rows]);y=np.array([calc(a,stream) for a in st])
 valid=np.array([all(p>=4 and q<=2 for p,q in a['screen']) for a in rows])
 return dict(stable=ci(z[:,0,0]-z[:,1,0]),restore=ci(z[valid,1,1]-z[valid,0,1]),stream=ci(y[:,0,0]-y[:,1,0]),escape=ci(y[:,1,1]-y[:,0,1]))
def fork(g,f):
 rows=pk(f);p=pk('first'+str(g));assert len(p)==len(rows)
 table={}
 for a,blocks in zip(rows,p):
  assert len(blocks)==5
  for j,v in enumerate(blocks):
   k,t,w=v['clear'],v['single'],v['actual']
   assert k==a['clear']['caps'][j] and w==a['learn']['caps'][j]
   keys=['all']
   if not v['step']:
    assert k==w==t
    keys+=['identical']
   else:
    keys+=['differ','drop' if v['dropped'] else 'kept','full' if v['full'] else 'vacancy','heur_yes' if v['would_accept'] else 'heur_no','h_won' if v['history'] else 'other_won']
   for key in keys:table.setdefault(key,[]).append([k-t,t-w,k-w,v.get('pred',0)])
 out={k:dict(n=len(a),first=sum(u[0] for u in a),later=sum(u[1] for u in a),total=sum(u[2] for u in a),pred=sum(u[3] for u in a)) for k,a in table.items()}
 for j,name in enumerate(['first','later','total']):
  out['all'][name+'_ci']=ci(np.array(table['all'])[:,j].reshape(-1,5).sum(1))
 return out
def decomp(f):
 z=margin(pk(f));i,d,s,y,u,b,o=z.T
 alt=d>.004+.25*s
 reject=(d>0)&~alt
 same=np.array([a['Q'][a['j']][:4]==a['Q'][0][:4] for a in pk(f)])
 ops={}
 for tag,case in [('rollback',o!=0),('keep_base',same&(o==0)),('rebuild',~same&(o==0))]:
  v=reject&case;ops[tag]=dict(n=v.sum(),net=y[v].sum(),rescues=u[v].sum(),breaks=b[v].sum())
 return dict(rejected_by_op=ops,sign_minus_risk=ci(y*reject),rejected=int(sum(reject)),rescues=int(sum(u[reject])),breaks=int(sum(b[reject])),
  by_tau=ci(y*((d>0)&(d<=.004))),by_sigma=ci(y*((d>.004)&~alt)),correlations=np.corrcoef([s,d,u+b,y]).tolist())
def verify():
 locks(('B_LOCK.json','B2_LOCK.json','B_CONFIRM.json','A_LOCK.json','A_CONFIRM.json'))
 acheck();acheck(True)
 out=dict(A=verifyA(),B=verifyB(),reA=verifyA('arv',30,'srv',33),reB=confirmB(),trainB=js('margin.json'),confirm_trainB=js('reMargin.json'),
          pairedA=prior_delta(),first20=fork(20,'av'),first30=fork(30,'arv'),rejection21=decomp('bv'),rejection32=decomp('brv'),
          phase='frozen-r pilot only',budget=dict(memory_root_per_batch=512,stream_per_batch=256,hold_roots_per_batch=1024,paid_steps=0),
          checks=js('before.json'),locks={k:sha(k) for k in ['LOCK.json','A_CONFIRM.json','B_CONFIRM.json','audit548.py','forkdiag.py']})
 out['status']='ADVANCE' if out['reA']['pass'] and out['reB']['pass'] else 'STOP_PILOT'
 assert not Path('dev').exists() and not Path('formal').exists()
 return out
if __name__=='__main__':
 z=verify()
 p=Path('RESULTS.json');text=dump(z)
 if p.exists():assert json.loads(text)==js(p)
 else:p.open('x',encoding='utf8').write(text)
 if Path('SHA256SUMS.txt').exists():
  listed=set()
  for line in Path('SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
   h,path=line.split('  ',1);assert sha(path)==h;listed.add(path)
  assert listed==set(f.as_posix() for f in Path('.').rglob('*') if f.is_file() and f.name!='SHA256SUMS.txt')
 print('VERIFIED',z['status'],sha(p))
