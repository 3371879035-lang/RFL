"""Independent, data-only pilot audit. Only read trusted local ledgers."""
from pathlib import Path
import pickle,json,hashlib
import numpy as np
from scipy.special import expit
from scipy.stats import t
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def js(f):return json.loads(Path(f).read_bytes())
def dump(a):return json.dumps(a,ensure_ascii=False,allow_nan=False,indent=1,default=lambda v:v.item())
def locks():
 for f in ('LOCK.json','COMMIT.json','SCORES.json'):
  for k,v in js(f).items():assert sha(k)==v,k
 assert js('before.json')==js('after.json')
 for k,v in js('before.json').items():
  n,f=k.split('/')
  assert sha(next(Path('..').glob('*v'+n))/f)==v
def load(name,g,n):
 x,y=[pickle.loads(Path(name+s+'.pkl').read_bytes()) for s in ('','_scores')]
 assert len(x)==len(y)==n
 for i,(u,v) in enumerate(zip(x,y)):
  assert u['r']==v['r']==23010000000000000+g*10**9+i
 return list(zip(x,y))
groups=('all','seen','unseen')
def subset(rows,k):
 return rows if k=='all' else [a for a in rows if a[0]['r']%2==int(k=='seen')]
def ci(v):
 x=np.asarray(v,float);n=len(x)
 if not n:return {'n':0,'total':0}
 m=x.mean();u=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n) if n>1 else 0
 return dict(n=n,total=int(x.sum()),mean=m,lo=m-u,hi=m+u,wtl=[int((x>0).sum()),int((x==0).sum()),int((x<0).sum())])
def comp(win,base):
 a=np.asarray(win,int);b=np.asarray(base,int)
 assert a.shape==b.shape and np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all()
 return dict(net=ci((a-b).sum(1)),rescues=(a>b).sum(),breaks=(a<b).sum(),flip_roots=(a!=b).any(1).sum())
def cap(l):
 assert sum(z[1] for z in l)==1024 and all(0<u<=256 for q,u,y in l)
 assert all(z[2]!=None for z in l[:-1])
 return sum(y!=None and not y[2] for q,u,y in l)
gate=js('regate.json')
def menu(z,key):
 c,d,x,h=[z[a] for a in ('C','D','x','cand')]
 assert 1<=len(c)<=8 and len(c)==len(set(c)) and len(d)==len(set(d)) and d[0]==c[0]
 assert (x is None)==(h is None) and h not in c
 use=x is not None and float(x@np.array(gate[key]['w']))>0
 assert d==(c[:7]+[h] if use else c)
 return use
def validate(v,Q):
 j,q,p,inv,verified=v
 assert j in Q and q in Q and q==(j if p>0 and not(verified and inv<=.5) else Q[0])
modes=('clear','local','always','split')
def stream(rows):
 out={}
 for k in groups:
  part=subset(rows,k);save={};err={};ev={};L={};Y={}
  for m in modes:
   stats=[];loss=[];wins=[]
   for a,v in part:
    ls=a['local' if m=='split' else m];y=np.array(v[m]);assert y.shape==(8,16) and np.isin(y,[0,1]).all() and len(ls)==8
    nc=[];rep=0
    for b,z in enumerate(ls):
     assert z['log'][0][0]==a['clear'][b]['log'][0][0]
     menu(z,'end');validate(z[m],z['D'])
     nc.append(cap(z['log']));first=z['log'][0][2]
     if not first[2]:rep+=sum(r!=None and not r[2] and r[0]==first[0] for q,u,r in z['log'][1:])
    score=y.sum(1);chg=np.diff(a['shifts'])!=0
    speed=next((j+1 for j in range(2,8) if score[j-2:j+1].min()>=8),9)
    stats.append([sum(nc),score.sum(),sum(nc[:2]),rep,speed*1024,nc[0],np.array(nc[1:])[~chg].sum(),np.array(nc[1:])[chg].sum()])
    loss.append(nc);wins.append(y)
   L[m]=np.array(loss);Y[m]=np.array(wins)
   save[m]=dict(zip(['captures','escape','early','repeat','speed_steps','initial','continuing','switching'],np.sum(stats,0)))
  assert np.array_equal(L['local'],L['split'])
  for m in modes[:-1]:
   err[m]=ci((L[m]-L['split']).sum(1))
   ev[m]=comp(Y['split'].reshape(len(part),-1),Y[m].reshape(len(part),-1))
  xy=np.array([[z['split'][1]!=z['local'][1] for z in a['local']] for a,v in part])
  flip=Y['split']!=Y['local'];assert not flip[~xy].any()
  s=np.array([[-1]+list((np.diff(a['shifts'])!=0).astype(int)) for a,v in part])
  delta=Y['split']-Y['local']
  out[k]=dict(n=len(part),totals=save,saved=err,escapes=ev,changed=xy.sum(),flips=flip.any(2).sum(),
   blocks={t:dict(n=(s==j).sum(),changed=xy[s==j].sum(),net=delta[s==j].sum()) for j,t in [(-1,'initial'),(0,'continuing'),(1,'switching')]})
 return out
def stable(rows):
 out={}
 for k in groups:
  part=subset(rows,k)
  counts={m:np.array([[cap(l) for l in a[m]] for a,v in part]) for m in modes[:-1]}
  counts['split']=counts['local']
  for a,v in part:
   for m in modes[:-1]:assert len(a[m])==5 and all(l[0][0]==a['old'] for l in a[m])
  out[k]=dict(totals={m:int(c.sum()) for m,c in counts.items()},saved={m:ci((c-counts['split']).sum(1)) for m,c in counts.items() if m!='split'},by_encounter=(counts['clear']-counts['split']).sum(0).tolist())
 return out
def fail(rows):
 strict=[]
 for a,v in rows:
  screen=np.array(v['screen']);assert screen.shape==(2,2) and np.all((screen>=0)&(screen<=8))
  ok=bool((screen[:,0]>=4).all() and (screen[:,1]<=2).all())
  assert ok==('Y' in v)
  if not ok:continue
  z=a['one'];menu(z,'one')
  assert z['C'][0]==a['old'] and (z['cand'] is not None)==any(h not in z['C'] for h in z['past'])
  assert z['cand'] is None or z['cand'] in z['past']
  for m,value in z['views'].items():validate(value,z['D'] if m in ('local','split') else z['C'])
  for k in ['Y','discover']:
   assert set(v[k])==set(z['C']+z['D']+([z['cand']] if z['cand'] else []))
   assert all(len(u)==16 and np.isin(u,[0,1]).all() for u in v[k].values())
  strict.append((a,v))
 out={}
 for k in groups:
  sub=subset(strict,k);n=len(sub);Y={};q={};chall={};N={}
  Y['old']=np.array([v['Y'][a['old']] for a,v in sub])
  for m in ['clear','local','history_only','split']:
   q[m]=[a['one']['views'][m][1] for a,v in sub]
   chall[m]=[a['one']['views'][m][0] for a,v in sub]
   Y[m]=np.array([v['Y'][p] for (_,v),p in zip(sub,q[m])])
   N[m]=np.array([v['Y'][p] for (_,v),p in zip(sub,chall[m])])
  def change(m,h,proposals=False):
   val=chall if proposals else q
   return np.array([i!=j for i,j in zip(val[m],val[h])])
  def test(m,h):
   diff=change(m,h);j=change(m,h,True);u=Y[m]-Y[h];assert not u[~diff].any()
   return dict(**comp(Y[m],Y[h]),different_nominee=j.sum(),different_commit=diff.sum(),same_nominee_changed_commit=(diff&~j).sum())
  ask=np.array([a['one']['cand'] is not None for a,v in sub]);adm=np.array([a['one']['C']!=a['one']['D'] for a,v in sub])
  cand=np.array([p==a['one']['cand'] for p,(a,v) in zip(q['split'],sub)])
  cand_j=np.array([p==a['one']['cand'] for p,(a,v) in zip(chall['split'],sub)])
  def funnel(ref):
   ch=adm&change('split',ref);fl=ch&np.any(Y['split']!=Y[ref],1)
   d=(Y['split']-Y[ref]).sum(1)
   return dict(exists=ask.sum(),admitted=adm.sum(),nomination_changed=(adm&change('split',ref,True)).sum(),
    commit_changed=ch.sum(),flip=fl.sum(),positive=(d[fl]>0).sum(),negative=(d[fl]<0).sum(),tie=(d[fl]==0).sum(),net=d[fl].sum())
  assert np.array_equal(Y['local']-Y['clear']+Y['split']-Y['local'],Y['split']-Y['clear'])
  eligible=[a['one'] for a,v in sub]
  def discover(opts):
   return np.array([v['Y'][max(Q,key=lambda p:sum(v['discover'][p]))] for (_,v),Q in zip(sub,opts)])
  attainable={key:comp(discover([u[key] for u in eligible]),Y['old']) for key in ['C','D']}
  attainable['forced_slot']=comp(discover([u['C'][:7]+[u['cand']] if u['cand'] else u['C'] for u in eligible]),Y['old'])
  admitted_hist=np.array([v['Y'][a['one']['cand']] if a['one']['cand'] else v['Y'][a['old']] for a,v in sub])
  out[k]=dict(n=n,old_escape=Y['old'].sum(),vs_old={m:comp(Y[m],Y['old']) for m in q},nominee_vs_old={m:comp(N[m],Y['old']) for m in q},
    vs_clear={m:test(m,'clear') for m in ['local','history_only','split']},score_only=test('split','local'),slot_only=test('split','history_only'),
    slot_funnel=funnel('history_only'),joint_on_admitted=funnel('clear'),h_nominated=cand_j.sum(),h_selected=cand.sum(),discover_confirm=attainable,
    admit_candidate_vs_old=comp(admitted_hist[adm],Y['old'][adm]),rejected_candidate_vs_old=comp(admitted_hist[ask&~adm],Y['old'][ask&~adm]))
 return out
def hold(rows):
 # Reconstruct the combined value from frozen per-menu descriptors with an independent graph least-squares solve.
 heads=js('bfit.json')['heads'];alpha,beta=js('blend.json')
 valid=[]
 for a,v in rows:
  assert ('Q' in a)==bool(v['Y'])
  if 'Q' not in a:continue
  n=len(a['Q']);p=a['p'];X=a['desc'];A=[];b=[]
  assert 1<n<=8 and np.array(v['Y']).shape==(n,24) and np.isin(v['Y'],[0,1]).all()
  assert np.allclose(X[:,1:16],p)
  (m,o),(t,y)=a['practice'];assert not o[2] and not y[2] and (t>m or y[0]>o[0] or y[1]>o[1])
  for i in range(n):
   for j in range(i+1,n):
    diff=X[i]-X[j];avg=(X[i]+X[j])/2
    def calc(k):
     prob,direction=heads[k]
     return expit(np.r_[1,abs(diff),avg]@prob)*(2*expit(diff@direction)-1)
    b.append(calc(0) if not i else (1-p[0,0])*calc(1)-p[0,0]*calc(2))
    A.append((np.eye(n)[i]-np.eye(n)[j])[1:])
  d=alpha*np.r_[0,np.linalg.lstsq(A,b,rcond=None)[0]]+beta*(p[:,0]-p[0,0])
  assert np.allclose(d,a['d'],atol=1e-7) and a['j']==1+d[1:].argmax()
  valid.append((a,v))
 out={}
 for k in groups:
  sub=subset(valid,k)
  val=np.array([a['d'][a['j']] for a,v in sub])
  base=np.array([v['Y'][0] for a,v in sub]);test=np.array([v['Y'][a['j']] for a,v in sub])
  sign=np.where(val[:,None]>0,test,base);risk=np.where(val[:,None]>.004,test,base)
  out[k]=dict(n=len(sub),sign_n=(val>0).sum(),risk_n=(val>.004).sum(),direct=comp(test,base),sign=comp(sign,base),risk=comp(risk,base),diff=comp(risk,sign),quartiles=[dict(n=len(ix),pred=val[ix].sum()*24,direct=(test[ix]-base[ix]).sum(),sign=(sign[ix]-base[ix]).sum(),risk=(risk[ix]-base[ix]).sum()) for ix in np.array_split(np.argsort(val,kind='stable'),4)])
 return out
def audit():
 locks()
 rows=load('mem',20,512)
 m=stable(rows);f=fail(rows);s=stream(load('flow',22,512));h=hold(load('hold',21,2048))
 a=m['all'];b=s['all'];c=f['all']
 gates=dict(stable=a['saved']['clear']['lo']>0,stable_both=all(m[k]['saved']['clear']['total']>0 for k in groups[1:]),
  fewer_captures=b['saved']['clear']['total']>0,more_escapes=b['escapes']['clear']['net']['total']>0,
  same_practice=b['saved']['local']['wtl']==[0,512,0],
  terminal_both=all(s[k]['escapes']['local']['net']['total']>0 for k in groups),
  active=c['vs_clear']['split']['flip_roots']>c['vs_clear']['local']['flip_roots'],
  recovery=c['vs_old']['split']['net']['lo']>0,recovery_clear=c['vs_clear']['split']['net']['lo']>0,recovery_local=c['score_only']['net']['total']>0,
  hold_both=all(h[k]['risk']['net']['total']>0 for k in groups[1:]),hold_sign=h['all']['diff']['net']['total']>0)
 status='ADVANCE' if all(gates.values()) else 'STOP_PILOT'
 if status=='STOP_PILOT':assert not Path('dev').exists() and not Path('formal').exists()
 return dict(status=status,gates=gates,stable=m,stream=s,strict=f,hold=h,checks=js('before.json'),sha={f:sha(f) for f in ['audit549.py','LOCK.json','COMMIT.json','SCORES.json']})
if __name__=='__main__':
 z=audit();f=Path('RESULTS.json')
 if f.exists():assert js(f)==json.loads(dump(z))
 else:f.open('x',encoding='utf8').write(dump(z))
 if Path('SHA256SUMS.txt').exists():
  refs=set()
  for line in Path('SHA256SUMS.txt').read_text().splitlines():
   h,k=line.split('  ',1);assert sha(k)==h;refs.add(k)
  assert refs==set(p.as_posix() for p in Path('.').rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt')
 print('VERIFIED',z['status'],sha(f))
