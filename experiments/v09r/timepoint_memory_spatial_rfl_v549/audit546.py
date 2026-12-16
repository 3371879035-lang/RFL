"""Independent reconstruction: no policy, neural framework or simulator import."""
from pathlib import Path
import gzip,hashlib,json,sys,math
import numpy as np
from scipy.stats import t,nct,beta,binom
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def gz(p):
 with gzip.open(p,'rt') as f:
  for s in f:yield json.loads(s)
def ci(x):
 x=np.asarray(x,float);n=len(x)
 if not n:return dict(n=0)
 m=x.mean();sd=x.std(ddof=1) if n>1 else 0.;u=float(t.ppf(.975,n-1)*sd/n**.5) if n>1 else 0.
 return dict(n=n,total=float(x.sum()),mean=float(m),sd=float(sd),lo=float(m-u),hi=float(m+u),wtl=[int((x>0).sum()),int((x==0).sum()),int((x<0).sum())])
def power(n,e):
 if n<2:return 0.
 return float(nct.sf(t.ppf(1-e['alpha'],n-1),n-1,n**.5*e['mean']/(2*e['sd'])))
def exact_power(n,p,a):
 if not n:return 0.
 k=int(binom.ppf(a,n,.10))-1
 return float(binom.cdf(k,n,p))
def endpoint(x,N,k,repeat=False):
 e=ci(x);n=e['n'];a=.05/k
 e.update(alpha=a,passed=False,need=None,power4096=0.)
 if n<2:return e
 if repeat:
  c=int(e['total']);upper=float(beta.ppf(1-a,c+1,n-c)) if c<n else 1.
  e.update(bound=upper,p_adj=min(1.,float(binom.cdf(c,n,.1))*k),passed=upper<=.1)
  if e['mean']>=.1:return e
  p=.05+e['mean']/2
  ns=np.arange(1,4097);pw=binom.cdf(binom.ppf(a,ns,.1)-1,ns,p)
  good=np.flatnonzero(pw>=.80)
  e.update(need=math.ceil((int(good[0])+1)*N/n) if len(good) else None,power4096=exact_power(4096*n//N,p,a))
 else:
  if not e['sd']:return e
  se=e['sd']/n**.5
  b=float(e['mean']-t.ppf(1-a,n-1)*se)
  e.update(bound=b,passed=b>0,p_adj=min(1.,float(t.sf(e['mean']/se,n-1))*k))
  if e['mean']<=0:return e
  l,h=1,2
  while h<2**26 and power(h,e)<.8:h*=2
  while h-l>1:
   j=(l+h)//2
   if power(j,e)>=.8:h=j
   else:l=j
  e.update(need=math.ceil(h*N/n) if power(h,e)>=.8 else None,power4096=power(4096*n//N,e))
 return e
def check_training(out,base):
 from rankstats546 import choose_head
 assert choose_head(list(gz(out/'headfit.gz')),base)==read(out/'heads.json')
 carry=True 
 rec=read(out/'terminal.json')
 assert len(rec)==36
 for rep in range(3):
  for j,(lo,hi,steps) in enumerate([(0,256,450),(256,640,850),(640,1024,1510)]):
   seen=set()
   with (out/f'practice{rep}{j}.jsonl').open() as f:
    for line in f:
     r,a,z=json.loads(line);assert (r,a) not in seen;seen.add((r,a))
     check=z[2][5];screen=check['screen']
     assert len(check['checks'])==4 and z[2][3][0]==z[1][1]
     assert not screen
     cl=0
     if screen:
      assert len(screen)==len(z[2][3])
      if min(screen[0])>=2:cl=1
      elif max(screen[0])<=1:cl=2 if any(all(u>v for u,v in zip(p,screen[0])) for p in screen[1:]) else 3
     assert check['cls']==cl
     if carry:assert all(y[2][0][0]==x[1] for x,y in zip(z,z[1:]))
     assert len(z)==4 and all(sum(row[1] for row in b[2])==1024 for b in z)
   assert seen=={(base+(10+rep)*10**9+2*i+1,a) for i in range(lo,hi) for a in 'rsdx'}
   if j:
    records=list(gz(out/f'screen{rep}{j}.gz'))
    n=len(records)
    def hardcount(a,b):return sum([u['cls'] for u in q[a]['cases']]==[1,2] for q in records[:b])
    assert n in range(4096,7169,512) and (n==7168 or min(hardcount(a,n) for a in 'rsdx')>=34)
    assert all(min(hardcount(a,b) for a in 'rsdx')<34 for b in range(4096,n,512))
    assert [q['root'] for q in records]==[base+(30+rep*2+j-1)*10**9+2*i+1 for i in range(n)]
    for a in 'rsdx':
     assert all(u[a]==u['r'] for u in records)
     valid=set()
     for q in records:
      h=q[a]
      for u in h['cases']:
       assert 60<=u["t"]<76 and sum(h['checks'])>=3 and u['receipt'][2]==0
       c=u['screen'];z=c[0]
       if min(z)>=2:cl=1
       else:
        assert max(z)<=1
        cl=2 if any(x>z[0] and y>z[1] for x,y in c[1:]) else 3
       assert cl==u['cls']
       valid.add((q['root'],u['env'],cl,tuple(h['old'])))
     picked=list(gz(out/f'extra{rep}{a}{j}.gz'))
     stable={r:Q[0] for r,s,l,Q,t in picked if not s and l==1}
     switched={r:Q[0] for r,s,l,Q,t in picked if s and l==2}
     both=stable.keys()&switched.keys()
     assert len(both)==min(64,hardcount(a,n)) and all(stable[r]==switched[r] for r in both)
     assert len(picked)==len({(r,l) for r,s,l,Q,t in picked})==224
     assert all((r,s,l,tuple(Q[0])) in valid and len(Q)<=8 for r,s,l,Q,t in picked)
   for a in 'rsdx':
    v,=[v for v in rec if (v['rep'],v['k'],v['arm'])==(rep,j,a)]
    assert sum(v['drawn'])==32*steps and sum(v['counts'])==2*hi+224*j
    assert v['sha']==sha(out/f'{rep}{a}{j}.npz') and v['steps']==steps and v['menus']==2*hi+224*j and v['seed']==base//10**12*100+rep and v['params']==34767
def loss(tr):
 assert sum(u[1] for u in tr)==1024
 return sum(u[2]!=None and not u[2][2] for u in tr)
def stats(row,marks,a):
 z=row[a];g=marks[a];assert len(z)==len(g)==8 and all(len(v)==16 for v in g)
 fail=[loss(tr) for q,tr in z]
 same=[];allrec=[];censored=0
 for q,tr in z:
  first=tr[0][2];f=[u[2] for u in tr[1:] if u[2] and not u[2][2]]
  same.append(sum(v[0]==first[0] for v in f) if not first[2] else 0)
  allrec.append(len(f) if not first[2] else 0)
  censored+=sum(v[1] for v in tr if v[2]==None)
 score=np.sum(g,1)
 speed=next((i+1 for i in range(2,8) if min(score[i-2:i+1])>=8),9)
 shift=np.diff(row['shifts'])!=0
 return dict(fail=sum(fail),early=sum(fail[:2]),esc=int(score.sum()),time=speed*1024,repeat=sum(same),recapture=sum(allrec),censored=censored,
  initial=fail[0],stable=int(np.sum(np.array(fail[1:])[~shift])),switch=int(np.sum(np.array(fail[1:])[shift])),**{'b'+str(i):n for i,n in enumerate(fail)})
def recompute(feats,rates,raw):
 from exclusive import project
 z=list(map(np.array,feats));p=z[0][:,1:16]
 assert np.allclose(p[:,[0,6,12]],rates)
 u=(1-rates[0,0])*rates[:,1]-rates[0,0]*rates[:,2];u[0]=0
 if rankcfg['enabled']:u=project(p,z,rankcfg['model'])
 assert np.allclose(raw,u,atol=2e-7)
 return u
def panel(j,rows,N):
 GATE=True # fixed 1000, cross-block guard on
 vals={};extra={};counts={};firstbad={}
 def add(key,v,main=False):
  tab=vals if main else extra
  tab.setdefault(key,[]).append(float(v))
  if main and v<0:firstbad.setdefault(key,r)
 def acc(k,v):counts[k]=counts.get(k,0)+int(v)
 for row,y in rows:
  r=row['root'] if j==2 else row['r']
  if j==0:
   acc('candidates',len(row['pool'])-1);assert len(row['pool'])<=8
   if 'a' not in row:continue
   assert row['a'][0] in row['pool'][1:] and row['q'] in row['menu'] and len(row['menu'])<=8
   a,o=row['a'],row['o'];A=np.array(y['a']);Q=np.array(y['q']);assert A.shape==Q.shape==(24,3)
   partial=not o[2][2] and not a[2][2] and (a[1]>o[1] or any(a[2][i]>o[2][i] for i in (0,1)))
   assert np.all(np.abs(Q[:,2]-A[:,2])<=y['D'])
   diff=Q[:,2]-A[:,2];rev=row['q']!=a[0]
   if 'challenge' in row:
    rates=np.array(row['base_rates']);base=rates[0,0]
    gain=recompute(row['rank_features'],rates,row['values'])
    assert row['challenge']['j']==1+np.argmax(gain[1:]) or np.isclose(gain[row['challenge']['j']],gain[1:].max(),atol=2e-7)
    assert abs(gain[row['challenge']['j']]-row['challenge']['scores']['raw'])<2e-7
    assert np.array_equal(y['hold_menu'][0],A[:,2]) and np.array_equal(y['hold_menu'][row['menu'].index(row['q'])],Q[:,2])
    ch=row['challenge'];idx=ch['j'];qs=row['menu'][idx]
    assert 1<=idx<len(row['menu']) and ch['profit']==ch['scores'][ch['winner']]
    assert ch['op']==(0 if qs==o[0] else 1 if qs[:4]==a[0][:4] else 2)
    assert partial==(ch['key']=='local1') and row['q']==(qs if ch['profit']>0 else a[0])
    assert np.array_equal(Q[:,2],y['challenge'] if rev else A[:,2])
   name='escape' if a[2][2] else 'partial' if partial else 'other'
   add(name+'_revision',diff.mean());acc(name+'_changed',rev)
   if partial:
    add('hold',diff.mean(),True)
    acc('rescue',(diff>0).sum());acc('break',(diff<0).sum());acc('rollback',row['q']==o[0])
    acc('append',row['q'][9]>=0)
    for i in (0,1):
     if a[2][i] and not o[2][i]:
      acc('axis'+str(i)+'_lost',((A[:,i]==1)&(Q[:,i]==0)).sum());acc('axis'+str(i)+'_kept',A[:,i].sum())
   if 'p' not in row:continue
   assert not any(q in (o[0],a[0]) for q in row['unseen'])
   p={k:np.array(v) for k,v in row['p'].items()}
   assert len(row['unseen'])>=2 and all(len(v)==len(row['unseen']) for v in p.values())
   if 'mismatch' in p:assert row['donor'][2][:3]==row['a'][:3] and row['donor'][0]!=r
   Y=np.array(y['Y']);assert Y.shape==(len(row['unseen']),24)
   assert np.all(abs(Y-A[:,2])<=y['Du'])
   truth=Y.mean(1);err={k:np.var(v-truth) for k,v in p.items()};f=p['full'].argmax();u=p['repeat'].argmax()
   for k,v in p.items():
    add('mse_'+k,err[k]);add('escape_'+k,truth[v.argmax()])
    if k!='full':
     add('relative_'+k,err[k]-err['full'],k in ('pre','summary','mismatch'))
     add('top_'+k,truth[f]-truth[v.argmax()],k=='pre')
     acc('change_'+k,f!=v.argmax())
   if truth[f]==truth[u]:add('repeat',p['full'][f]-p['full'][u]>.05 and p['repeat'][u]-p['repeat'][f]>.05,True)
  elif j==1:
   if 'matched' in row:
    assert len(row['matched'])==2 and all(t[2][2]==0 and t[0]==row['old'] for q,t in row['matched'])
    assert np.shape(y['matched'])==(2,2,16)
    for g,menu,screen in zip(row['matched'],row['matched_menu'],y['matched_screen'],strict=True):
     assert g[0] in menu and menu[0]==row['old'] and np.shape(screen)==(len(menu),16)
   loss(row['warm'])
   for a in ('keep','clear'):
    assert len(row[a])==5 and all(tr[0][0]==row['old'] for q,tr in row[a])
   keep=sum(loss(tr) for q,tr in row['keep']);clear=sum(loss(tr) for q,tr in row['clear'])
   add('loss',clear-keep,True);acc('keep',keep);acc('clear',clear)
   for label in ('stable','changed'):
    pin,prior=row[label+'_invalid']
    assert 0<=pin<=1
    if len(row[label][2])>1:
     rates=np.array(row[label+'_base_rates']);base=rates[0,0]
     gain=recompute(row[label+'_features'],rates,row[label+'_values'])
     assert np.isclose(gain[row[label+'_nom']],gain[1:].max(),atol=2e-7)
     m=row[label+'_mem']
     assert m['M']==(row[label+'_nom'] if (not prior or pin>.5 or not GATE) and row[label+'_profit']>0 else 0)
     assert m['O']==(m['o']['j'] if m['o']['profit']>0 else 0)
     rule=memcfg['rules'][1]
     yhat=np.array(m['z'])@rule['w']
     assert np.allclose(yhat,m['pred']) and m['mode']==rule['mode']
     use=m['mode']=='always' or m['mode']=='adaptive' and yhat[0]>0
     assert m['use']==use and row[label][0]==row[label][2][m['M'] if use else m['O']]
   change=row['changed'][0]!=row['old'];same=row['stable'][0]!=row['old']
   assert all(row[k][1][0]==row['old'] and row[k][0] in row[k][2] for k in ('changed','stable'))
   assert len(y['options'])==len(row['changed'][2])<=8
   for q,op in zip(row['changed'][2],y['options']):
    assert len(op['screen'])==len(op['discover'])==len(op['confirm'])==16
    assert np.all(abs(np.array(op['confirm'])-np.array(y['old'])[:,2])<=op['D'])
    if q==row['changed'][0]:assert op['confirm']==np.array(y['changed'])[:,2].tolist()
   assert np.shape(y['evidence'])==(2,2,8)
   expired=all(sum(a)>=4 and sum(b)<=2 for a,b in y['evidence'])
   assert np.all(abs(np.array(y['changed'])[:,2]-np.array(y['old'])[:,2])<=y['D'])
   gain=np.mean(np.array(y['changed'])[:,2]-np.array(y['old'])[:,2])
   add('all_recovery',gain);add('all_withdrawal',int(change)-int(same))
   if expired:
    acc('stable_withdraw',same);acc('switch_withdraw',change);add('withdraw',int(change)-int(same),True);add('recovery',gain,True)
  else:
   assert np.all(abs(np.array(y['r'])-np.array(y['s']))<=y['action_divergence'])
   Z={a:stats(row,y,a) for a in 'rsdmxc'}
   assert all(len({str(row[a][b][1][0][:3]) for a in Z})==1 for b in range(8))
   for key in 'RSDX':
    assert all(row['carry_'+key][b][1][0][0]==row['carry_'+key][b-1][0] for b in range(1,8))
    valscarry=stats(row,y,"carry_"+key)
    for name,n in valscarry.items():acc('carry_'+key+'_'+name,n)
    if key=='R':carryR=valscarry
    else:
     for name,n in valscarry.items():add('carry_'+key+'_'+name,(n-carryR[name])*(-1 if name=='esc' else 1))
   for a,z in Z.items():
    for key,n in z.items():acc(a+'_'+key,n)
    if a!='r':
     for key,n in z.items():add(a+'_'+key,(n-Z['r'][key])*(-1 if key=='esc' else 1),(a=='s' and key in ('fail','early','esc','time','repeat')) or (a=='m' and key=='fail'))
 keys=[['relative_pre','relative_summary','relative_mismatch','top_pre','hold','repeat'],['withdraw','recovery','loss'],['s_fail','s_early','s_esc','s_time','s_repeat','m_fail']][j]
 tests={k:endpoint(vals.get(k,[]),N,len(keys),k=='repeat') for k in keys}
 return dict(tests=tests,diagnostics={k:ci(v) for k,v in extra.items()},counts=counts,negative_example=firstbad)
def plan(tests,N):
 for n in range(N,4097,64):
  for k,e in tests.items():
   if not e['need'] or e['need']>n:break
   if k=='repeat' and exact_power(n*e['n']//N,.05+e['mean']/2,e['alpha'])<.80:break
  else:return n
 return None
def verify_targets(out):
 for f in out.glob('*.data.npz'):
  with np.load(f) as z:
   y=z['y'];m=z['mask'][:,:,0]
   disc=z['discovery'];conf=z['confirmation']
   assert disc.shape==(*m.shape,3) and conf.shape==(*m.shape,12)
   assert (disc<=1).all() and (conf<=1).all() and np.allclose(conf.mean(2),y[:,:,0])
   rec=z['extensions'];dist=z['distance'];sal=z['salience']
   assert np.all(28*m.sum(1)+2*(rec[:,:,0]>=0).sum(1)==248)
   assert np.isfinite(sal).all() and np.all(sal>=0)
   idx,i=np.where(rec[:,:,0]>=0);a,b,left,right=rec[idx,i].astype(int).T
   assert ((a>=0)&(a<=b)&(b<m.sum(1)[idx])).all()
   assert ((left>=0)&(left<=1)&(right>=0)&(right<=1)).all()
   hits=disc.sum(2).astype(int);hits=hits[:,:,None]-hits[:,None,:]
   sz=np.full(hits.shape,3)
   for ai,bi,val in ((a,b,left-right),(b,a,right-left)):
    np.add.at(hits,(idx,ai,bi),val);np.add.at(sz,(idx,ai,bi),1)
   pred=(abs(hits)/sz+dist)*np.sqrt(sz)+dist
   ok=m[:,:,None]&m[:,None,:]
   assert np.allclose(pred[ok],sal[ok],atol=2e-6)
   pairs=z['links']
   assert (pairs==pairs.transpose(0,2,1)).all() and (pairs<=12).all()
   assert ((abs(y[:,:,0,None]-y[:,None,:,0])*12<=pairs+1.e-4)|~(m[:,:,None]&m[:,None,:])).all()
   d,c,u=y[:,:,13:22].reshape(*m.shape,3,3).sum(2).transpose(2,0,1)
   assert ((0<=u)&(u<=c)&(c<=d)&(d<=12)).all()
   assert np.allclose(y[:,:,8]*12,d,atol=1e-5)
   assert np.allclose(y[:,:,1]*d,c,atol=1e-5) and np.allclose(y[:,:,2]*c,u,atol=1e-5)
   assert np.allclose((y[:,:,0]-y[:,0:1,0])[m]*12,(2*u-c)[m],atol=1e-5)
   assert np.allclose(y[:,:,22]*12,u,atol=1e-5) and np.allclose(y[:,:,23]*12,c-u,atol=1e-5)
   assert np.array_equal(((1-conf[:,0:1])*conf).sum(2),np.rint(y[:,:,22]*12))
   # padding is not an action: assert empty slots have empty confirmations and labels
   assert not conf[~m].any() and not y[~m].any()
   assert np.array_equal((conf[:,0:1]*(1-conf)).sum(2)*m,np.rint(y[:,:,23]*12))
   if f.name[1]=='d':assert not z['h'][...,37:].any() and not z['ph'][...,37:].any()
def verify_cal(out):
 for a in 'rsdx':
  with np.load(out/f'cal{a}.npz') as f:x,y,pred=f['X'],f['rows'],f['pred']
  from calstats546 import estimates
  assert (y[:,0]>=0).all() and (y[:,0]<5632).all() and (y[:,6]<=y[:,5]).all()
  assert len(set(y[:,0]))==len(y)//2==5632
  assert np.array_equal(y[:,:2],np.array([(i,j) for i in range(5632) for j in range(2)]))
  assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(pred).all()
  assert np.allclose(y[1::2,4]*12,y[1::2,7])
  cfg,pp=estimates(x,y,a,read('recipe.json')['bits'][0]=='1')
  assert np.allclose(pp,pred) and cfg==read(out/'calibration.json')[a]
def verify(out,base,sizes):
 global rankcfg,memcfg
 from est546 import estimate_memory,estimate_rank
 rankcfg=read(out/'rank.json')['r'];memcfg=read(out/'memory.json')['r']
 for a in 'rsdx':
  with np.load(out/f'rank_{a}.npz') as f:
   n=f['n'];assert len(n)==2048 and min(n)>0 and max(n)<=8
   c,g,y,r=[np.split(f[k],np.cumsum(n)[:-1]) for k in ('compact','geo','Y','raw')]
   assert f['Y'].shape==(sum(n),12) and np.isin(f['Y'],[0,1]).all()
   z=estimate_rank(list(zip(zip(c,g),y,r)),read('recipe.json')['geo'],a)
   assert z==read(out/'rank.json')[a]
  m=np.load(out/f'mem_{a}.npy')
  assert np.array_equal(m[:,:2],[(i,k) for i in range(2048) for k in range(2)])
  assert not np.any(m[m[:,2]==0,3:7]) and np.isfinite(m).all()
  assert estimate_memory(m)==read(out/'memory.json')[a]
 verify_cal(out);verify_targets(out)
 assert all(sha(p)==h for p,h in read('LOCK.json').items())

 check_training(out,base)
 assert read(out/'OPEN.json')['seal']==sha(out/'SEAL.json')
 assert all(sha(out/k)==v for k,v in read(out/'SEAL.json').items())
 panels=[];plans=[];dev=True
 for j,N in enumerate(sizes):
  c=out/f'commit{j}.gz';g=out/f'grade{j}.gz'
  assert c.stat().st_mtime_ns<=(out/'SEAL.json').stat().st_mtime_ns<=(out/'OPEN.json').stat().st_mtime_ns<=g.stat().st_mtime_ns
  rows=list(zip(gz(c),gz(g),strict=True))
  key='root' if j==2 else 'r'
  assert len(rows)==N and all(a[key]==b[key]==base+(20+j)*10**9+i for i,(a,b) in enumerate(rows))
  v=panel(j,rows,N);tests=v['tests']
  coverage=j!=0 or (tests['top_pre']['n']>=N/2 and tests['relative_mismatch']['n']>=N/4)
  dev &= coverage and all(e['passed'] for e in tests.values())
  v['coverage']=coverage;v['N']=N;plans.append(plan(tests,N))
  v['maps']={k:panel(j,rows[i::2],N//2) for i,k in enumerate(('held_out','familiar'))}
  panels.append(v)
 return dict(panels=panels,plan=plans,pass_all=bool(dev),seal=sha(out/'SEAL.json'),weights=sha(out/'terminal.json'))
def verdict():
 assert read("recipe.json")["bits"]=="1000"
 assert all(sha(k)==v for k,v in read('PILOT_LOCK.json').items())
 assert sum(v['ref'] for v in read('wire.json')['rows'])==36
 assert sum(v['cases'] for v in read('wire.json')['parity'])==104
 d=verify(Path('dev'),21910000000000000,[768,512,512])
 status='STOP_DEV' if not d['pass_all'] else 'STOP_POWER' if None in d['plan'] else 'ADVANCE'
 result=dict(dev=d)
 if status=='ADVANCE' and Path('formal').exists():
  assert read('FORMAL.json')==dict(sizes=d['plan'],lock=sha('LOCK.json'),dev=d['seal'])
  f=verify(Path('formal'),22110000000000000,d['plan'])
  result['formal']=f;status='FORMAL_PASS' if f['pass_all'] else 'FORMAL_FAIL'
 elif status!='ADVANCE':assert not Path('formal').exists() and not Path('FORMAL.json').exists()
 return dict(status=status,**result)
if __name__=='__main__':
 res=verdict()
 if Path('RESULTS.json').exists():assert res==read('RESULTS.json')
 else:
  with open('RESULTS.json','x') as f:json.dump(res,f,indent=2,allow_nan=False)
 if Path('SHA256SUMS.txt').exists():
  for line in Path('SHA256SUMS.txt').read_text().splitlines():
   h,k=line.split('  ',1);assert sha(k)==h
 print('VERIFIED',res['status'],sha('RESULTS.json'))
