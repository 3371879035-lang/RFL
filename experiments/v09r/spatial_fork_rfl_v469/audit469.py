"""Independent read-only reconstruction from committed choices and native receipts. No actor or physics imports."""
import hashlib,json,sys,math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import t
from scipy.optimize import minimize
D=Path(__file__).resolve().parent
def read(p):return json.loads((D/p).read_bytes())
def sha(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
def dig(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def verify(p):
 a=read(p)
 for f,h in a['files'].items():assert sha(f)==h,(p,f)
 return a
def roots(rows,b,n,offset=0):assert [x['root'] for x in rows]==list(range(b*10**12+offset,b*10**12+offset+n))
def utility(z):return sum(a*b for a,b in zip(z['y'],[.2,.15,.65]))
def eligible(pair):
 if not pair:return False
 a,b=pair;return a['when'][0]>=0 and a['y'][2]==0 and b['y'][2]==0 and b['y'][0]==1 and b['n']>a['when'][0]
def label(arms):
 if arms is None:return 0
 a,p,u,h=arms;f=a['when'][0]
 if not eligible((a,p)) or not h['y'][2] or min(u['routehit'],h['routehit'])<0 or max(u['routehit'],h['routehit'])>=f:return 0
 if not u['y'][2] and h['localhit']>h['routehit']:return 1
 if u['y'][2] and u['bypass'] and h['bypass']:return 2
 return 0
def bound(rows,m):
 x,y=np.array(rows,float).T;num=float(x.sum());den=float(y.sum());support=int(sum(y>0));a=num/den if den else None;lo=hi=None
 if support>=2 and len(x)>=2:
  se=(x-y*a).std(ddof=1)/math.sqrt(len(x))/y.mean();off=float(se*t.ppf(1-.05/(2*m),len(x)-1));lo=a-off;hi=a+off
 return dict(point=a,lower=lo,upper=hi,num=num,den=den,roots=len(x),supported=support,passed=lo is not None and lo>0)
def scan_dev(i):
 z=read(f'dev{i}.json');roots(z,2130,48,48*i);c=Counter();details=[]
 for r in z:
  local=0;fixed=0;legacy=0
  for k,ls in enumerate(r['rows']):
   pair=r['x']['pairs'][k];assert bool(ls)==eligible(pair)
   if not ls:continue
   local+=1;tab=Counter()
   for tt in ls:
    anyok=False
    for e in tt:
     q=tuple(e['q']);b=label(e['quad']);tab[q]+=bool(b);anyok|=q[1]>=0 and bool(b)
    c['per_tape']+=anyok
   val=max((n for q,n in tab.items() if q[1]>=0),default=0);fixed+=val;legacy+=max((n for q,n in tab.items() if q[1]==-2),default=0);c['stable']+=val>=2
   for mode in ('true','sealed','shuffle'):c[mode]+=tab.get(tuple(r['x']['rows'][k][mode]['q']),0)
  c['eligible']+=local;c['eligible_roots']+=bool(local);c['fixed']+=fixed;c['legacy_fixed']+=legacy;details.append((fixed-legacy,4*local))
 c['den']=4*c['eligible'];c['roots']=len(z);c['passed']=bool(c['eligible_roots']>=8 and c['fixed']>=.075*c['den'] and c['true']>c['sealed'] and c['true']>0)
 logged=read(f'gate{i}.json');assert all(logged[k]==c[k] for k in logged)
 return dict(**logged,matched_ceiling_difference=bound(details,1))
def ledger(row):
 assert sum(n for n,y in row['log'])==1536 and all(0<n<=256 for n,y in row['log']);return row['log']
def verify_row(src,st,row):
 ledger(row);assert row['key']==st['key']==dig([st['v'],st['pre']]);assert row['old']==st['pre']['old'] and row['p']==st['pre']['p']
 a=None if row['mode']=='sealed' or not all(st['pairs']) else st['pairs'][row['k'] if row['mode']=='true' else 1-row['k']]
 if row['sw']:assert a and utility(a[1])>utility(a[0]) and row['preheld']==row['p']
 else:assert row['preheld']==row['old']
 pair=row['second']
 if row['held']!=row['preheld']:assert pair and row['held']==row['q'] and utility(pair[1])>utility(pair[0])
 old=row['old'];held=row['held'];negative=(row['sw'] and a and a[0]['routehit']>=0) or (pair and row['preheld']==old and held!=old and pair[0]['routehit']>=0)
 rev=bool(src and src[1]>=0 and old[1]>=0 and held[1:]!=old[1:] and negative)
 assert rev==row['revoked'] and bool(rev and held[0]==old[0])==row['local_kept']
def calibration():
 d=read('cal_raw.json');roots(d,2150,128);c=read('cal.json');y=np.array([r['ys'] for r in d]).mean(1);x=np.array([r['pre']['logit'] for r in d]);assert np.allclose(c['freq'],(1+y.sum(0)*4)/514)
 for l,tv,w in zip(x.T,y.T,c['coef']):
  def obj(v):
   h=v[0]+v[1]*l;return np.mean(np.logaddexp(0,h)-h*tv)+.0005*(v[0]**2+(v[1]-1)**2)
  fit=minimize(obj,[0.,1.],bounds=[(-15,15),(0,5)]);assert abs(obj(fit.x)-obj(w))<1e-8
 return c
def mechanism():
 z=read('mech_commit.json');g=read('mech_grades.json');roots(z,2160,128);roots(g,2160,128);cal=calibration();keys=['brier_backtrack','brier_close','brier_survival','over_seal','over_shuffle','route_BminusA','B_gain'];rows={k:[] for k in keys};c=Counter();sse=np.zeros((3,3));qq=Counter()
 for r,gr in zip(z,g):
  x=r['x'];p=x['pre'];qq[str(p['p'][0])]+=1;truth=np.array([v['y'] for v in gr['forecast']]);assert len(truth)==4
  l=np.array(p['logit']);coef=np.array(cal['coef']);pr=1/(1+np.exp(-np.clip(coef[:,0]+coef[:,1]*l,-25,25)));assert np.allclose(pr,p['prob'])
  err=((truth-pr)**2).sum(0);freq=((truth-cal['freq'])**2).sum(0);sse+=np.stack([((truth-1/(1+np.exp(-l)))**2).sum(0),err,freq])
  for k,d in zip(keys,freq-err):rows[k].append((d,4))
  den=0;hits=Counter()
  for j,pair in enumerate(x['pairs']):
   arms=x['rows'][j];ok=eligible(pair);den+=4*ok;c['complete_trials']+=bool(pair);c['partial_trials']+=ok
   for arm,row in arms.items():
    verify_row(None,x,row);gg=gr['chain'][j][arm];assert len(gg)==4
    if ok:
     q=row['q'];c[arm+'_addressed']+=q[1]>=0
     for v in gg:
      res=label(v);hits[arm]+=bool(res);c[arm+('_synergy' if res==1 else '_prevention' if res==2 else '_neither')]+=1
   c['changed']+=arms['true']['q']!=arms['shuffle']['q']
  c['partial_roots']+=den>0
  for k,arm in zip(keys[3:5],('sealed','shuffle')):rows[k].append((hits['true']-hits[arm],den))
  src=x['rows'][0]['true']['held'];c['source_addressed']+=src[1]>=0;ds=[]
  for j,br in enumerate(r['branches']):
   rr=br['row'];verify_row(src,br,rr);rev=rr['revoked'];ds.append(int(rev));name='B' if j else 'A';c[name+'_revoked']+=rev;c[name+'_kept_local']+=rr['local_kept'];c[name+'_mapped']+=rr['old'][1]>=0;c[name+'_bought']+=br['pre']['buy']
   old,new=gr['transfer'][j];assert len(old)==len(new)==4
   if j:rows[keys[6]].append((int(rev)*np.mean([utility(v)-utility(u) for u,v in zip(old,new)]),int(rev)))
  rows[keys[5]].append((ds[1]-ds[0],1))
 vals={k:bound(v,7) for k,v in rows.items()};return dict(metrics=vals,passed=all(x['passed'] for x in vals.values()),counts=dict(c),first_locals=qq,brier_raw_cal_freq=(sse/512).tolist())
def speed():
 z=read('speed_commit.json');g=read('speed_grades.json');roots(z,2170,64);roots(g,2170,64);kk=['steps','early','recurrence'];data={k:[] for k in kk};s=[Counter(),Counter()]
 for r,gg in zip(z,g):
  val=[];ref=r['arms'][0][0]['v'];assert ref==r['arms'][1][0]['v'];types=[i for i,m in enumerate(ref['when']) if m>=0]
  for i,bl in enumerate(r['arms']):
   early=opp=num=0;ok=[]
   for j,b in enumerate(bl):
    log=ledger(b['row']);s[i]['paid_steps']+=1536
    if j<2:
     done=[u for n,u in log if u is not None];early+=sum(u[2]==0 for u in done);s[i]['early_finished']+=len(done)
    comparison=gg['blocks'][j];v=comparison[1+i];assert len(v)==4;ok.append(sum(y['y'][2] for y in v)>=2)
    if j>=4:
     for a,test in zip(comparison[0],v):
      for k in types:
       if a['when'][k]>=0:opp+=1;num+=test['when'][k]>=0
   at=next((j+1 for j in range(2,8) if all(ok[j-2:j+1])),None);v=[(at or 8)*1536,early,num,opp];val.append(v)
   for k,count in zip(('sum_steps','early_failed','repeated','opp','reached'),[*v,at is not None]):s[i][k]+=count
  a,b=val;assert a[3]==b[3]
  for k,obs in zip(kk,[(b[0]-a[0],1),(b[1]-a[1],1),(b[2]-a[2],a[3])]):data[k].append(obs)
 vals={k:bound(v,3) for k,v in data.items()};return dict(metrics=vals,passed=all(z['passed'] for z in vals.values()),arms=[dict(x,mean_steps=x['sum_steps']/64,mean_early=x['early_failed']/64,rate=x['repeated']/x['opp'] if x['opp'] else None) for x in s])
def result():
 panels=sorted(D.glob('gate*.json'));dev=[scan_dev(i) for i in range(len(panels))];frozen=['PROTOCOL.md','METHOD.md','audit469.py']+[x.name for x in D.glob('dev*.json')]+[x.name for x in panels]
 ans=dict(development=dev)
 if (D/'finish.json').exists():
  names=['pretrain.json','lock.json','seal.json','open.json','finish.json'];locks=[verify(x) for x in names];ts=[x['ns'] for x in locks];tr=read('final_fit.json');assert tr['seconds']>=900 and tr['mid']>=450 and ts[0]<tr['start_ns']<tr['end_ns']<ts[1]<ts[2]<ts[3]<ts[4]
  assert dev[locks[0]['panel']]['passed'];assert all((D/f'{k}_commit.json').stat().st_mtime_ns<=ts[2]+1000000 and (D/f'{k}_grades.json').stat().st_mtime_ns>=ts[3]-1000000 for k in ('mech','speed'))
  frozen+=names;ans.update(status='FORMAL_COMPLETE',training=tr,timestamps_ns=ts,mechanism=mechanism(),learning=speed())
 else:
  assert not any(v['passed'] for v in dev) and not (D/'lock.json').exists() and not (D/'open.json').exists();ans.update(status='DEVELOPMENT_NO_GO')
 for i in range(len(dev)):
  w=read('wire.json' if i==0 else f'wire{i}.json');roots(w,2110,4);assert all(z['sealed_null'] and z['base_equiv'] and z['macro'][1]>=2 and z['total']==1536 for z in w)
 ans['sha256']={k:sha(k) for k in frozen};return ans
if __name__=='__main__':
 ans=result()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as out:json.dump(ans,out,ensure_ascii=False,indent=2,allow_nan=False)
 if (D/'RESULTS.json').exists():assert read('RESULTS.json')==ans
 print('VERIFIED',ans['status'])

