"""File-only reconstruction; no imports from the policy, simulator, or training code."""
import json,math,sys,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import t
from scipy.optimize import minimize
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def check(f):
 x=read(f)
 for p,h in x['files'].items():assert sha(p)==h,p
 return x
def dig(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def roots(z,b,n,i=0):assert [r['root'] for r in z]==list(range(b*10**12+i,b*10**12+i+n))
def repair(a,b):return not a['y'][2] and not b['y'][2] and a['when'][0]>=0 and b['y'][0] and b['n']>a['when'][0]
def label(z):
 if not z:return 0
 o,d,u,b=z
 if not repair(o,d) or not b['y'][2] or min(b['routehit'],u['routehit'])<0 or o['when'][0]<=max(b['routehit'],u['routehit']):return 0
 if not u['y'][2] and b['localhit']>b['routehit']:return 1
 return 2 if u['y'][2] and b['bypass'] and u['bypass'] else 0
def U(y):return float(np.dot(y,[.2,.15,.65]))
def ci(rows,k):
 x,y=np.asarray(rows,float).T;n=len(y);a=x.sum()/y.sum() if y.sum() else None;l=h=None
 if (y>0).sum()>=2:
  off=t.ppf(1-.05/(2*k),n-1)*np.std(x-y*a,ddof=1)/np.sqrt(n)/y.mean();l=float(a-off);h=float(a+off)
 return dict(point=float(a) if a is not None else None,low=l,high=h,support=int((y>0).sum()),num=float(x.sum()),den=float(y.sum()),passed=bool(l is not None and l>0))
def gatepred(g,x):
 st=int(np.argmax(x[:3]));return float(np.r_[1.,(np.array(x)-g['mean'])/g['sd']]@np.array(g['coef'])+g['bias'][st])
def verify_gate(tag,code,off,nfit,ncal):
 fit=read(tag+'_gatefit.json');cal=read(tag+'_gatecal.json');saved=read(tag+'_gate.json');roots(fit,code,nfit,off);roots(cal,code+1,ncal,off)
 def ys(v):
  assert len(v['ledger'])==3 and all(sum(n for n,f in a)==1536 for a in v['ledger'])
  return [sum(f for n,f in a) for a in v['ledger']]
 def second(data):return [(v['x2'],ys(v)[1]-ys(v)[2]) for v in data if v['can2']]
 def ridge(pairs):
  x=np.array([a for a,b in pairs]);y=np.array([b for a,b in pairs]);mu=x.mean(0);sd=np.maximum(.1,x.std(0));A=np.column_stack((np.ones(len(x)),(x-mu)/sd));pen=np.diag([.001]+[max(3.,.3*len(x))]*x.shape[1]);w=np.linalg.solve(A.T@A+pen,A.T@y)
  return dict(mean=mu,sd=sd,coef=w,bias=[0.,0.,0.])
 def first(v,g):
  stop,one,two=ys(v);return stop-(two if v['can2'] and gatepred(g,v['x2'])>0 else one)
 for i,expected in enumerate(saved):
  a=[v['arms'][i] for v in fit];b=[v['arms'][i] for v in cal];pts=second(a)
  for j in range(4):
   g=ridge(second([v for k,v in enumerate(a) if k%4!=j]));pts+= [(v['x1'],first(v,g)) for k,v in enumerate(a) if k%4==j]
  g=ridge(pts)
  for k in (2,0,1):
   sample=second(b) if k==2 else [(v['x1'],first(v,g)) for v in b if v['x1'][k]]
   g['bias'][k]=sum(y-gatepred(g,x) for x,y in sample)/(len(sample)+4)
  for k in g:assert np.allclose(g[k],expected[k]),(tag,k)
 return saved
def check_voi(data,gates):
 out=[]
 for i,g in enumerate(gates):
  c=Counter();d=[]
  for r in data:
   v=r['arms'][i];L=v['ledger'];assert all(sum(n for n,f in led)==1536 for led in L)
   n,a,b=[sum(f for n,f in led) for led in L];one=gatepred(g,v['x1'])>0;two=bool(v['can2'] and gatepred(g,v['x2'])>0);cost=b if two else a;actual=cost if one else n
   for k,z in [('first_buy',one),('second_buy',one and two),('skipped_nonbeneficial',not one and cost>=n),('skipped_beneficial',not one and cost<n),('gated_fail',actual),('stop_fail',n),('always_fail',b),('n',1)]:c[k]+=int(z)
   d.append((b-actual,1))
  out.append(dict(c,savings_vs_always=ci(d,1)))
 return out
def indicators(x,grades):
 f=x['f'];p=f['pre'];assert dig([f['v'],p])==f['key'];count=Counter();out=Counter()
 for k,pair in enumerate(f['pairs']):
  assert all(len(v['spatial'])==v['n'] for v in pair);rep=repair(*pair);count['eligible']+=rep
  for name,z in grades[k].items():
   row=f['rows'][k][name];assert row['key']==f['key'] and row['charged']==f['rows'][k]['full']['charged'];assert len(z)==4
   if rep:
    count[name+'_routes']+=row['q'][1]>=0;h=[label(v) for v in z];out[name]+=sum(a!=0 for a in h);count[name+'_synergy']+=h.count(1);count[name+'_prevent']+=h.count(2)
 return out,count
def development(i,tag):
 z=read(f'dev{i}.json');roots(z,2230,64,64*i);c=Counter();dd={s:[] for s in ('summary','sealed','shuffle')}
 for x in z:
  hits,n=indicators(x,x['chains']);c.update(n);c.update(hits);c['eligible_roots']+=bool(n['eligible']);c['full_hit_roots']+=bool(hits['full'])
  for s in dd:dd[s].append((hits['full']-hits[s],4*n['eligible']))
 mech_go=c['eligible_roots']>=8 and c['full_hit_roots']>=2 and c['full']>max(c['summary'],c['sealed']);stat=read(f'devstat{i}.json');assert all((v==mech_go if k=='mechanism_go' else v==c[k]) for k,v in stat.items())
 w=read(f'wire{i}.json');roots(w,2210,4);assert all(a['spatial_aligned'] and a['sealed_null'] and a['native_frames'] for a in w)
 raw=read(tag+'_gatecheck.json');roots(raw,2282,48,256*i);g=check_voi(raw,verify_gate(tag,2280,256*i,256 if i else 96,96 if i else 48));s=g[0];gate_go=0<s['first_buy']<s['n'] and s['skipped_nonbeneficial']>0 and s['gated_fail']<=s['always_fail']
 return dict(mechanism=stat,selected_routes={k:c[k+'_routes'] for k in ('full','summary','shuffle','sealed')},paired={k:ci(v,3) for k,v in dd.items()},gate_validation=g,gate_go=gate_go,passed=bool(gate_go and mech_go),training=read(tag+'_fit.json'))
def verifyrow(row,g=None):
 L=row['log'];assert sum(n for k,n,y in L)==1536;assert all(k in ('entry','probe1','probe2','deploy') and 0<n<=256 for k,n,y in L)
 assert sum(k=='entry' for k,n,y in L)==1 and sum(k=='probe1' for k,n,y in L)==2*int(row['ans'] is not None) and sum(k=='probe2' for k,n,y in L)==2*int(row['ans2'] is not None)
 assert (row['ans'] is not None)==(row['g1']>0)
 for label_,a in [('probe1',row['ans']),('probe2',row['ans2'])]:
  if a:assert [(n,y) for k,n,y in L if k==label_]==[(q['n'],q['y']) for q in a]
 if row['h']!=row['old']:
  a=row['ans'];assert row['h']==row['p'] and a and U(a[1]['y'])>U(a[0]['y']) and a[1]['y'][2]>=a[0]['y'][2]
 if row['held']!=row['h']:
  a=row['ans2'];assert row['held']==row['q'] and a and U(a[1]['y'])>U(a[0]['y']) and a[1]['y'][2]>=a[0]['y'][2]
 o=row['old'];h=row['h'];end=row['held'];s=row['src']
 adverse=(h!=o and row['ans'] and row['ans'][0]['routehit']>=0) or (h==o and end!=o and row['ans2'] and row['ans2'][0]['routehit']>=0)
 rev=bool(s and s[1]>=0 and o[1]>=0 and end[1:]!=o[1:] and adverse);assert rev==row['rev'] and (rev and end[0]==o[0])==row['local_kept']
 return L
def mechanism():
 c=Counter();m=read('mech_commit.json');g=read('mech_grades.json');roots(m,2260,128);roots(g,2260,128);raw=read('cal_raw.json');roots(raw,2250,128);cal=read('cal.json');ys=np.array([v['ys'] for v in raw]);assert np.allclose(cal['freq'],(ys.sum((0,1))+1)/514)
 verify_gate('final',2290,0,256,96)
 logits=np.array([v['pre']['logit'] for v in raw])
 for l,ty,w in zip(logits.T,ys.mean(1).T,cal['coef']):
  def loss(v):
   u=v[0]+l*v[1];return (np.logaddexp(0,u)-ty*u).mean()+.0005*(v[0]**2+(v[1]-1)**2)
  fit=minimize(loss,[0.,1.],bounds=[(-15,15),(0,5)]);assert abs(loss(w)-fit.fun)<1e-8
 keys=['brier_backtrack','brier_close','brier_terminal','vs_summary','vs_sealed','vs_shuffle','withdraw','gain'];data={k:[] for k in keys};sse=np.zeros((3,3))
 for x,y in zip(m,g):
  hits,ct=indicators(x,y['chains']);c.update(ct);c.update(hits);c['repair_roots']+=bool(ct['eligible']);f=x['f'];l=np.asarray(f['pre']['logit']);cf=np.array(cal['coef']);pr=1/(1+np.exp(-np.clip(cf[:,0]+cf[:,1]*l,-25,25)));assert np.allclose(pr,f['pre']['prob'])
  z=np.array([v['y'] for v in y['forecast']]);ee=((z-pr)**2).sum(0);eb=((z-cal['freq'])**2).sum(0);sse+=np.stack([((z-1/(1+np.exp(-l)))**2).sum(0),ee,eb])
  for k,h in zip(keys,eb-ee):data[k].append((h,4))
  for k,a in zip(keys[3:6],('summary','sealed','shuffle')):data[k].append((hits['full']-hits[a],4*ct['eligible']))
  verifyrow(x['src']);fl=[]
  for j,(row,grades) in enumerate(zip(x['branches'],y['transfer'])):
   verifyrow(row);flag=row['rev'];fl.append(int(flag));s='B' if j else 'A';c[s+'_revoked']+=flag;c[s+'_local_kept']+=row['local_kept'];c[s+'_route']+=row['old'][1]>=0;c[s+'_buy']+=row['ans'] is not None
   if j:data[keys[-1]].append((flag*np.mean([U(b['y'])-U(a['y']) for a,b in zip(*grades)]),int(flag)))
  data['withdraw'].append((fl[1]-fl[0],1))
 st={k:ci(v,8) for k,v in data.items()};return dict(counts=dict(c),metrics=st,brier=(sse/512).tolist(),passed=all(v['passed'] for v in st.values()))
def learning():
 z=read('speed_commit.json');g=read('speed_grades.json');roots(z,2270,64);roots(g,2270,64);ks=['steps','early','recurrence'];data={k:[] for k in ks};cs=[Counter(),Counter()]
 for x,y in zip(z,g):
  val=[];ref=x['arms'][0][0]['v'];assert ref==x['arms'][1][0]['v'];types=[i for i,a in enumerate(ref['when']) if a>=0]
  for i,arm in enumerate(x['arms']):
   c=cs[i];ok=[];ef=opp=rec=0
   for j,b in enumerate(arm):
    row=b['row'];L=verifyrow(row);c['first_buy']+=bool(row['ans']);c['second_buy']+=bool(row['ans2']);c['blocks']+=1;c['physical']+=1536
    for k,n,v in L:
     c[k+'_steps']+=n;c[k+'_fail']+=v is not None and v[2]==0
     if j<2:
      ef+=v is not None and v[2]==0;c['early_'+k+'_fail']+=v is not None and v[2]==0;c['early_'+k+'_steps']+=n
    a=y['bl'][j][0];test=y['bl'][j][1+i];ok.append(sum(v['y'][2] for v in test)>=2)
    if j>=4:
     for v,w in zip(a,test):
      for k in types:
       if v['when'][k]>=0:opp+=1;rec+=w['when'][k]>=0
   cp=next((k+1 for k in range(2,8) if all(ok[k-2:k+1])),None);steps=(cp or 8)*1536;val.append((steps,ef,rec,opp))
   for k,v in zip(('steps','early','repeated','opportunities','attained'),(steps,ef,rec,opp,cp is not None)):c[k]+=v
  a,b=val;assert a[-1]==b[-1]
  for k,v in zip(ks,[(b[0]-a[0],1),(b[1]-a[1],1),(b[2]-a[2],a[3])]):data[k].append(v)
 st={k:ci(v,3) for k,v in data.items()};return dict(metrics=st,arms=[dict(c) for c in cs],passed=all(v['passed'] for v in st.values()))
def result():
 tags=['warm','short1'][:len(list(D.glob('devstat*.json')))];dev=[development(i,tag) for i,tag in enumerate(tags)];files=['PROTOCOL.md','METHOD.md','audit470.py']+[p.name for p in D.iterdir() if p.name.startswith(('dev','wire','warm','short1','attempt','revision'))];out=dict(development=dev)
 if (D/'finish.json').exists():
  names=['pretrain.json','lock.json','seal.json','open.json','finish.json'];locks=[check(n) for n in names];ts=[n['ns'] for n in locks];fit=read('final_fit.json')
  assert dev[-1]['passed'] and ts[0]<fit['start_ns']<fit['end_ns']<ts[1]<ts[2]<ts[3]<ts[4] and fit['seconds']>=900 and fit['mid']>=450
  for k in ('mech','speed'):assert (D/f'{k}_commit.json').stat().st_mtime_ns<=ts[2]+1000000 and (D/f'{k}_grades.json').stat().st_mtime_ns>=ts[3]-1000000
  files+=names;out.update(status='FORMAL_COMPLETE',formal_fit=fit,timestamps_ns=ts,mechanism=mechanism(),learning=learning())
 else:
  assert dev and not any(p['passed'] for p in dev) and not any((D/f).exists() for f in ('lock.json','pretrain.json','open.json','final_fit.json','mech_commit.json','speed_commit.json'))
  files+=['world470.py','spatial470.py','brain470.py','fit470.py','loop470.py','voi470.py','run470.py'];out.update(status='DEVELOPMENT_NO_GO')
 out['hashes']={f:sha(f) for f in files};return out
if __name__=='__main__':
 r=result()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as o:json.dump(r,o,ensure_ascii=False,indent=2,allow_nan=False)
 if (D/'RESULTS.json').exists():assert read('RESULTS.json')==r
 print('VERIFIED',r['status'])

