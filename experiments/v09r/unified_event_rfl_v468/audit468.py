"""Independent file-only scorer; never imports an actor, grader or environment."""
import json,hashlib,sys,math,copy
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import t
from scipy.optimize import minimize
D=Path(__file__).resolve().parent
def read(p):return json.loads((D/p).read_bytes())
def sha(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def check(p):
 x=read(p)
 for k,h in x['files'].items():assert sha(k)==h,k
 return x
def roots(obs,start,n):assert [x['root'] for x in obs]==list(range(start*10**12,start*10**12+n))
def pg(p):return tuple(tuple(q) for q in p)
def inc(x):return np.asarray(x,float)
def U(a):return float(inc(a)@[.2,.2,.6])
def repairs(pair):
 if not pair:return set()
 a,b=pair
 return {i for i in (0,1) if not a['y'][2] and not b['y'][2] and a['marked'][i]>=0 and not a['y'][i] and b['y'][i]}
def category(env,p,q,trial,eligible):
 if not trial:return 'none'
 assert len(trial)==4 and len(p)==1 and len(q)==2 and q[:1]==p and q[0][0]!=q[1][0]
 o,d,u,j=trial;ok=repairs((o,d))&eligible
 if not (ok and q[1][0]==2 and j['y'][2] and d['hit'][0] and u['hit'][0]):return 'none'
 h=j['hit']
 if not u['y'][2] and all(h) and h[1][0][0]<h[0][0][0]:return 'synergy'
 if not env and u['y'][2] and any(u['hit'][0][0][0]<o['marked'][i] and u['bypass'][i] and j['bypass'][i] for i in ok):return 'prevention'
 return 'none'
def ci(rows,k):
 a=np.array(rows,float);x,y=a.T;num=float(sum(x));den=float(sum(y));n=len(y);support=int(sum(y>0));v=num/den if den else None
 obj=dict(numerator=num,denominator=den,n=n,support=support,point=v,lower=None,upper=None,passed=False)
 if support>=2:
  se=float((x-v*y).std(ddof=1)/np.mean(y)/np.sqrt(n));half=se*t.ppf(1-.05/(2*k),n-1);obj.update(lower=float(v-half),upper=float(v+half),passed=bool(v-half>0))
 return obj
def ledger(row,e):
 assert sum(z[0] for z in row['log'])==(112 if e else 1024)
 assert all(0<n<=(14 if e else 256) and (s is None or len(s)==3) for n,s in row['log'])
def blank():return {'v':{},'local':{},'held':()}
def replay(src,stage,row,e):
 m=copy.deepcopy(src);ledger(row,e);assert row['prekey']==digest([stage['v'],stage['pre']]) and row['initial']==list(src['held']) or row['prekey']==digest([stage['v'],stage['pre']]) and pg(row['initial'])==src['held']
 p=pg(row['p']);q=pg(row['q']);assert p==pg(stage['pre']['pg'])
 dropped=[];mode=row['mode'];pairs=stage['pairs']
 ans=None if mode=='sealed' or not all(pairs) else pairs[row['slot'] if mode=='true' else 1-row['slot']]
 def learn(k,old,new,activated):
  if not k:return
  d=inc(new)-inc(old);gain=U(new)-U(old);value=m['v'].get(k,0.);loc=m['local'].get(k,np.zeros(2))
  loc2=.5*loc+d[:2] if activated else loc;v2=.5*value+gain if activated else value
  m['local'][k]=loc2;m['v'][k]=v2;held=m['held']
  for i in (0,1):
   if loc[i]>0 and loc2[i]<=0:dropped.append((k,i))
  if held==k and v2<=0 and gain<0:m['held']=();dropped.append((k,2))
  elif v2>0 and gain>0 and (not held or v2>=m['v'].get(held,0)):m['held']=k
 if ans:learn(p,ans[0]['y'],ans[1]['y'],any(ans[1]['hit']))
 if row['asked'] and len(row['log'])>=7:
  a,b=row['log'][5][1],row['log'][6][1]
  if a is not None and b is not None:learn(q,a,b,a!=b)
 assert pg(row['held'])==m['held'] and dropped==[(pg(x),i) for x,i in row['revocations']]
 loc=[i for k,i in dropped if i<2 and src['local'].get(k,np.zeros(2))[i]>0 and m['local'][k][i]<=0]
 whole=bool(src['held'] and m['held']!=src['held'] and (src['held'],2) in dropped)
 assert sorted(loc)==sorted(row['local_loss']) and whole==row['policy_loss']
 return m
def recal(e):
 raw=read(f'cal_raw{e}.json');roots(raw,2050+e,192);x=inc([z['pre']['logits'] for z in raw]);y=inc([z['ys'] for z in raw]).mean(1);freq=(1+y.sum(0)*4)/(2+len(y)*4);cal=read(f'calibration{e}.json');assert np.allclose(cal['freq'],freq)
 for j,(b,s) in enumerate(cal['coef']):
  def loss(w):
   k=w[0]+w[1]*x[:,j];return (np.logaddexp(0,k)-k*y[:,j]).mean()+.0005*((w[1]-1)**2+w[0]**2)
  fit=minimize(loss,[0.,1.],bounds=[(-15,15),(0.,5.)]);assert abs(loss([b,s])-fit.fun)<1e-8
 return cal
MKEY=['brier_event1','brier_event2','brier_terminal','truth_minus_sealed','truth_minus_shuffle','withdraw_BminusA','benefit_after_withdraw']
def mechanism(e,rows,grades,cal):
 roots(rows,2060+e,128);roots(grades,2060+e,128);cnt=Counter();chs={a:Counter() for a in ('true','sealed','shuffle')};data={k:[] for k in MKEY};aux=[];sse=np.zeros((3,3))
 for x,y in zip(rows,grades):
  f=x['fold'];p=pg(f['pre']['pg']);logit=inc(f['pre']['logits']);coef=inc(cal['coef']);pr=1/(1+np.exp(-np.clip(coef[:,0]+coef[:,1]*logit,-24,24)));assert np.allclose(pr,f['pre']['prob'])
  truth=inc([z['y'] for z in y['forecast']]);assert len(truth)==4;ec=((truth-pr)**2).sum(0);eq=((truth-cal['freq'])**2).sum(0);er=((truth-1/(1+np.exp(-logit)))**2).sum(0);sse+=np.array([er,ec,eq])
  for key,value in zip(MKEY[:3],eq-ec):data[key].append((value,4))
  totals=Counter();den=0
  for k,(pair,dec,grade) in enumerate(zip(f['pairs'],f['rows'],y['chain'])):
   tags=repairs(pair);eligible=tags if e else tags&{0};cnt['completed_bought_pairs']+=bool(pair);cnt['donor_block_complete']+=all(f['pairs']);cnt['partial_any']+=bool(tags);cnt['wall_or_integrity_repairs']+=0 in tags;cnt['trap_or_timely_repairs']+=1 in tags
   cnt['true_vs_shuffle_different']+=dec['true']['q']!=dec['shuffle']['q'];cnt['eligible']+=bool(eligible);den+=4*bool(eligible)
   for arm,row in dec.items():
    m=replay(blank(),f,row,e)
    if k==0 and arm=='true':src=m
    q=pg(row['q']);ta=grade[arm];assert len(ta)==4
    if eligible:
     for trial in ta:
      knd=category(e,p,q,trial,eligible);chs[arm][knd]+=1;totals[arm]+=knd!='none'
   assert all(row['prekey']==f['prekey'] for row in dec.values())
  cnt['eligible_roots']+=den>0
  for key,arm in zip(MKEY[3:5],('sealed','shuffle')):data[key].append((totals['true']-totals[arm],den))
  flags=[];locs=[]
  for j,(branch,res) in enumerate(zip(x['transfer'],y['transfer'])):
   row=branch['row'];replay(src,branch,row,e);w=row['policy_loss'];flags.append(int(w));locs.append(len(set(row['local_loss'])));suf='B' if j else 'A';cnt['whole_'+suf]+=w;cnt['local_'+suf]+=locs[-1]
   if j:
    assert all(a['y']==b['y'] for a,b in zip(*res)) if row['held']==row['initial'] else True
    gain=np.mean([U(b['y'])-U(a['y']) for a,b in zip(*res)]);data[MKEY[6]].append((float(gain*w),int(w)))
  data[MKEY[5]].append((flags[1]-flags[0],1));aux.append((locs[1]-locs[0],2));cnt['with_incumbent']+=bool(src['held'])
 met={k:ci(v,7) for k,v in data.items()}
 return dict(metrics=met,passed=all(z['passed'] for z in met.values()),counts=dict(cnt),chain={k:dict(v) for k,v in chs.items()},brier_raw_cal_frequency=(sse/(4*len(rows))).tolist(),local_withdraw_difference_descriptive=ci(aux,1),calibration=cal)
def speed(e,rows,grades):
 roots(rows,2070+e,64);roots(grades,2070+e,64);hz=112 if e else 1024;keys=['restricted_steps','early_failures','same_error'];data={k:[] for k in keys};summary=[Counter(),Counter()];profiles=np.zeros((2,8))
 for x,y in zip(rows,grades):
  vals=[]
  for i,arm in enumerate(x['arms']):
   assert arm[0]['v']==x['arms'][0][0]['v'];types={k for k,t in enumerate(arm[0]['v']['marked']) if t>=0};epf=0;opp=rec=0;ok=[];s=summary[i]
   for j,b in enumerate(arm):
    row=b['decision'];ledger(row,e);s['paid_steps']+=hz
    if j<2:
     fin=[v for n,v in row['log'] if v is not None];epf+=sum(not v[2] for v in fin);s['early_finished']+=len(fin)
    control=y['blocks'][j][0];test=y['blocks'][j][i+1];sf=sum(v['y'][2] for v in test);profiles[i,j]+=sf;ok.append(sf>=2);assert len(control)==len(test)==4
    if j>=4:
     for a,v in zip(control,test):
      for k in types:
       if a['marked'][k]>=0:opp+=1;rec+=int(v['marked'][k]>=0)
   cp=next((j+1 for j in range(2,8) if all(ok[j-2:j+1])),None);cost=(cp or 8)*hz;vals.append((cost,epf,rec,opp))
   for k,value in zip(('steps','early_failures','recurrences','opportunities','attainment'),(cost,epf,rec,opp,cp is not None)):s[k]+=value
  a,b=vals;assert a[-1]==b[-1]
  for k,v in zip(keys,[(b[0]-a[0],1),(b[1]-a[1],1),(b[2]-a[2],a[3])]):data[k].append(v)
 met={k:ci(v,3) for k,v in data.items()}
 return dict(metrics=met,passed=all(z['passed'] for z in met.values()),arms=[dict(s,mean_steps=s['steps']/64,mean_early_failures=s['early_failures']/64,recurrence_rate=s['recurrences']/s['opportunities'] if s['opportunities'] else None,checkpoint_terminal_success=(p/256).tolist()) for s,p in zip(summary,profiles)])
def development(e):
 x=read(f'dev0_{e}.json');roots(x,2030+e,48);ct=Counter();pos=set()
 for row in x:
  f=row['fold'];p=pg(f['pre']['pg'])
  for i,gr in enumerate(row['grades']):
   pair=f['pairs'][i];tags=repairs(pair) if all(f['pairs']) else set();tar=tags if e else tags&{0};ct['changed']+=f['rows'][i]['true']['q']!=f['rows'][i]['shuffle']['q']
   if tar:
    pos.add(row['root']);ct['trials']+=1
    for a,g in gr.items():ct[a]+=sum(category(e,p,pg(f['rows'][i][a]['q']),v,tar)!='none' for v in g)
 assert (ct['true']>ct['sealed'] and len(pos)>=4) if not e else (len(pos)>0 and ct['changed']>0)
 return dict(ct,roots=len(pos))
def results():
 names=['pretrain.json','lock.json','seal.json','open.json','finish.json'];ts=[check(p)['ns'] for p in names];assert all(a<b for a,b in zip(ts,ts[1:]))
 result=dict(status='FORMAL_COMPLETE',timestamps_ns=dict(zip(names,ts)),manifest_hashes={p:sha(p) for p in names})
 for e,key in enumerate(('grid','dispatch')):
  w=read(f'wiring{e}.json');roots(w,2010+e,4);assert all(v['sealed_null'] and v['native_frames']>0 for v in w);tr=read(f'final_{e}.json');assert tr['seconds']>=600 and tr['mid']>=300
  for kind in ('speed','mech'):
   assert (D/f'{kind}{e}_commit.json').stat().st_mtime_ns<=ts[2]+1000000 and (D/f'{kind}{e}_grades.json').stat().st_mtime_ns>=ts[3]-1000000
  result[key]=dict(development=development(e),training=tr,short=read(f'warm_{e}.json'),mechanism=mechanism(e,read(f'mech{e}_commit.json'),read(f'mech{e}_grades.json'),recal(e)),speed=speed(e,read(f'speed{e}_commit.json'),read(f'speed{e}_grades.json')))
 return result
if __name__=='__main__':
 v=results()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
 if (D/'RESULTS.json').exists():assert read('RESULTS.json')==v
 print('Verified',[(k,v[k]['mechanism']['passed'],v[k]['speed']['passed']) for k in ('grid','dispatch')])

