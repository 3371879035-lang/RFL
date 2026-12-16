"""Independent v474 re-count: deliberately no policy, torch, or simulator imports."""
import json,sys,math,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.stats import t
from scipy.optimize import minimize
from detect474 import detect
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/(f+'.json')).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def verify(k):
 a=read(k)
 for f,h in a['files'].items():assert sha(f)==h,f
 return a['ns']
def paired(items,k):
 a=np.asarray(items,float).reshape(-1,2);n=len(a);m=int((a[:,1]>0).sum());p=l=u=sd=None
 if m:
  p=float(a[:,0].sum()/a[:,1].sum())
  if m>1:
   sd=float((a[:,0]-p*a[:,1]).std(ddof=1)/a[:,1].mean());w=float(t.ppf(1-.025/k,n-1))*sd/math.sqrt(n);l=p-w;u=p+w
 return dict(point=p,lower=l,upper=u,clusters=n,support=m,sd=sd,den=float(a[:,1].sum()),num=float(a[:,0].sum()))
def mean_ci(y,k):return paired([(a,1) for a in y],k)
def checkcal():
 out=[]
 for name,coef,start in [('cal_first','cal_first_coeff',0),('cal_onpolicy','cal',72)]:
  z=read(name);g=read(coef);assert [x['r'] for x in z]==read('manifest')['cal'][start:start+72];stats=[]
  for i,role in enumerate(('rfl','ordinary')):
   ns={}
   for key,w in g[role].items():
    a=[u for b in z for u in b['arms'][i] if u[0]==key and u[3]!='review'];ns[key]=len(a)
    x=np.array([u[1] for u in a]);y=np.array([u[2] for u in a]);x=np.log(np.clip(x,.0001,.9999)/np.clip(1-x,.0001,.9999))
    def loss(w):
     u=w[0]+w[1]*x;return (np.logaddexp(0,u)-u*y).sum()+.5*(w[0]**2+(w[1]-1)**2)
    v=minimize(loss,[0.,1.],bounds=[(-8,8),(.05,5)]);assert abs(v.fun-loss(w))<1.e-5
   stats.append(ns)
  out.append(stats)
 return out
def ledger(b,H):
 L=b['log'];assert L[0]['k']=='entry' and sum(k['n'] for k in L)==H
 old=b['old'];fin=b['held'];opts=b['opts'];assert len(set(map(tuple,opts)))==len(opts)
 tcost=0;by=defaultdict(list);seen=False;tested=set();counts=defaultdict(lambda:[0]*4)
 for j,l in enumerate(L):
  assert 0<l['n']<=256 and (l['y'] is not None or j==len(L)-1)
  if j:
   assert l['left']==H-tcost;seen|=l['i']==old and l['rh']>=0
   if l['k']!='review':assert (l['i']==l['best'])==(l['k']=='deploy')
  if l['y'] is not None:tested.add(l['i'])
  tcost+=l['n'];by[l['t']].append(l)
 for a in by.values():
  if a[0]['k']=='review':
   assert len(a)==2 and a[1]['k']=='review' and a[0]['i']==old and a[1]['i']!=old
   counts[str(a[1]['i'])][2*a[0]['y'][2]+a[1]['y'][2]]+=1
  else:assert len(a)==1
 assert dict(counts)==b['pairs'] and seen==b['seen'] and (fin==old or fin in tested)
 ct=counts[str(fin)];p=np.random.default_rng(474).dirichlet([v+.5 for v in ct],8192);delta=p[:,1]-p[:,2];post=[(delta>.05).mean(),(np.abs(delta)<=.05).mean(),(delta<-.05).mean()];assert np.allclose(post,b['post'])
 assert b['commit']==bool(fin!=old and post[0]>=.95 and b['risks'][fin]<b['risks'][old])
 assert b['durable']==(opts[fin] if b['commit'] else b['src'] or opts[old])
 assert b['rev']==bool(b['src'] and opts[old][1]>=0 and opts[old][1:]!=opts[fin][1:] and seen and fin in tested)
 return sum(l['y'] is not None and not l['y'][2] for l in L)
def mech():
 z=read('mechanism');g=read('mg');key={x['r']:x for x in z};groups=[];mx=Counter();modes=['full','summary','sealed','wrong','repeat']
 for x,y in zip(z,g):
  a=x['ans'];assert digest([x['pre'],x['qs'],[2,-1,-1,-1]])==x['key']
  if x['donor'] is not None:
   u=key[x['donor']];assert u['donor']==x['r'] and x['mapnum']!=u['mapnum'] and x['b']==u['b'];s=a['summary'];v=u['ans']['summary'];assert s[:3]==v[:3] and min(7,int(s[3]*8))==min(7,int(v[3]*8))
   if x['r']<x['donor']:groups.append([x,u])
  for name,arm in x['branch'].items():
   assert arm['key']==x['key'] and arm['charge']==x['truth']['n'] and arm['common']['q'] in x['qs'] and arm['free']['q'] in arm['menu']
   if name in ('summary','sealed'):assert arm['menu']==x['qs']
  x['_panels']=[{tuple(q):v for q,v in ls} for ls in y['data']]
 check=detect(groups);result=dict(detect=check,matched=2*len(groups),total=len(z))
 freqs=np.mean([np.mean(np.array(u['targets'])[:,:,:3],axis=(0,1)) for u in read('short_samples')],axis=0);result['frequency']=freqs.tolist()
 for variant in ('common','free'):
  c=Counter();errors=defaultdict(list);contrasts=defaultdict(list);freq=np.mean([np.mean([[z[2] for z in a] for a in u['targets']],0)[1] for u in read('short_samples')]);allcnt=Counter()
  for x in z:
   for name,arm in x['branch'].items():
    q=tuple(arm[variant]['q']);b=tuple(x['b'])
    for pan in x['_panels']:
     allcnt[name+'_n']+=1;allcnt[name]+=int(not pan[b]['y'][2] and pan[q]['routehit']>=0 and pan[q]['y'][2])
  for pair in groups:
   hits=Counter();n=0
   for x in pair:
    if x['entry']['y'][2]:continue
    n+=4;c['roots']+=1;bt=tuple(x['b']);arms=x['branch'];local=(2,-1,-1,-1)
    rep=not x['truth']['y'][2] and x['entry']['when'][0]>=0 and x['truth']['y'][0] and x['truth']['n']>x['entry']['when'][0];c['observed_partial']+=bool(rep)
    full=arms['full'][variant];wrong=arms['wrong'][variant]
    s0=sum(p[local]['y'][2] for p in x['_panels']);s1=sum(p[tuple(full['q'])]['y'][2] for p in x['_panels']);s2=sum(p[tuple(wrong['q'])]['y'][2] for p in x['_panels'])
    if s1!=s0:
     c['nonzero_local_comparison']+=1;c['correct_sign']+=int(full['pred']==np.sign(s1-s0));c['missed_sign']+=int(not full['pred'])
    c['unrealized_better_mismatch']+=int(s2>s1);c['paid_segment_changed']+=full['segment']!=wrong['segment']
    repeat=arms['repeat'][variant];same=lambda a:sum(p[tuple(a['q'])]['y'][2] for p in x['_panels'])
    if full['pred'] and repeat['pred'] and same(full)==same(repeat):
     c['repeat_ties']+=1;c['false_flip']+=full['pred']!=repeat['pred']
    for name,arm in arms.items():
     a=arm[variant];q=tuple(a['q']);c[name+'_route']+=q[1]>=0;c[name+'_different']+=a['q']!=full['q'];c[name+'_uncertain']+=not a['pred']
     for p in x['_panels']:
      o,l,b=p[bt],p[local],p[q];hit=int(not o['y'][2] and b['routehit']>=0 and b['y'][2]);hits[name]+=hit;c[name]+=hit
      if rep:c[name+'_partial_hits']+=hit
      errors[name].append((np.asarray(a['probs'])-b['y'])**2);errors[name+'_frequency'].append((freqs-b['y'])**2)
      if name=='full':
       c['full_local_escape']+=l['y'][2];c['full_actual_escape']+=b['y'][2]
      if rep and q[1]>=0:
       u=p[(bt[0],*q[1:])]
       if not o['y'][2] and not l['y'][2] and l['y'][0] and l['n']>o['when'][0] and b['y'][2] and min(b['routehit'],u['routehit'])>=0 and max(b['routehit'],u['routehit'])<o['when'][0]:
        if not u['y'][2] and b['localhit']>b['routehit']:c[name+'_synergy']+=1
        if u['y'][2] and u['bypass'] and b['bypass']:c[name+'_prevention']+=1
   for name in modes[1:]:contrasts[name].append((hits['full']-hits[name],n))
  result[variant]=dict(tallies=dict(c),all_roots=dict(allcnt),contrasts={k:paired(v,4) for k,v in contrasts.items()},brier={k:np.mean(v,0).tolist() for k,v in errors.items()})
 a=result['common'];c=Counter(a['tallies']);result['passed']=bool(len(groups)>=64 and c['roots']>=32 and all((a['contrasts'][k]['point'] or 0)>0 for k in ('summary','sealed','wrong')) and check.get('two_sided',1)<=.60 and c['repeat_ties'] and c['false_flip']/c['repeat_ties']<=.10)
 return result


def memory():
 data=read('memory');grades=read('tg');out={};srcs=0
 for x in data:
  ledger(x['source'],3072);srcs+=x['source']['commit']
 for j,name in enumerate(('stable','change')):
  c=Counter();gain=[];pre=[];strict=[];diff=[];probs=[];recs=[]
  for x,g in zip(data,grades):
   a,b=x['br'][j];fa=ledger(a,1536);fb=ledger(b,1536);diff.append(fb-fa)
   assert a['src']==x['source']['durable'] and b['src'] is None
   q=g['br'][j]['qs'];old=a['opts'][a['old']];end=a['opts'][a['held']];o=q.index(old);h=q.index(end);clean=q.index(b['opts'][b['held']])
   u,v=np.array(g['br'][j]['panels'])[:,:,:,2].mean(1);probs.append(v[h]-v[clean]);c['reused']+=int(o==h and old[1]>=0 and a['seen']);c['commits']+=a['commit'];c['trials']+=sum(l['k']=='review' for l in a['log'])//2
   c['clear_fail']+=fb;c['memory_fail']+=fa;c['all_strict']+=a['rev'];c['provisional']+=a['state']=='Provisional'
   if old[1]<0:continue
   c['carried']+=1;alts=[k for k,l in enumerate(q) if l[0]==old[0] and k!=o]
   if not alts:continue
   winner=max(alts,key=lambda k:u[k]);inv=bool(u[winner]-u[o]>=.25 and v[winner]-v[o]>=.25);good=bool(u[o]>=max(u[alts]) and v[o]>=max(v[alts]))
   c['verified_good']+=good;c['good_replaced']+=good and a['commit'];c['harmful']+=int(good and a['commit'] and v[h]<v[o]);c['invalid']+=inv
   delta=float(v[h]-v[o]);early=bool(h!=o and not a['seen']);flag=bool(a['rev'])
   gain.append((delta if inv else 0,int(inv)));pre.append((delta if inv and early else 0,int(inv)));strict.append((delta if inv and flag else 0,int(inv)))
   if inv:
    c['improved']+=delta>0;c['prevent']+=early;c['prevent_plus']+=early and delta>0;c['strict']+=flag;c['strict_plus']+=flag and delta>0;c['local_kept']+=flag and end[0]==old[0]
  out[name]=dict(counters=dict(c),invalid_gain=paired(gain,5),prevent_gain=paired(pre,5),strict_gain=paired(strict,5),vs_clear_fail=mean_ci(diff,5),vs_clear_escape=mean_ci(probs,5))
 a=Counter(out['stable']['counters']);b=Counter(out['change']['counters']);out['source_commits']=srcs
 out['passed']=bool(b['invalid']>=12 and (out['change']['invalid_gain']['point'] or 0)>0 and b['prevent_plus'] and b['strict_plus'] and a['verified_good']>=20 and a['harmful']/a['verified_good']<=.1 and srcs+a['commits']+b['commits'] and a['reused'] and a['memory_fail']<=a['clear_fail'])
 return out
def calstats(rows):
 out={};total=[]
 for k in ['deploy','probe','transfer','once']:
  u=np.array([[l['raw'],l['prob'],l['y'][2]] for l in rows if l['cl']==k],float).reshape(-1,3);total.extend(u)
  if not len(u):out[k]=dict(n=0);continue
  x,y,t=u.T;out[k]=dict(n=len(t),raw=x.mean(),after=y.mean(),actual=t.mean(),gap=y.mean()-t.mean(),brier_raw=np.mean((x-t)**2),brier=np.mean((y-t)**2))
 x,y,t=np.asarray(total).T;out['pooled']=[np.mean((x-t)**2),np.mean((y-t)**2)]
 out['passed']=bool(all(out[k]['n']>=20 and abs(out[k]['gap'])<=(.05 if k=='probe' else .08) for k in ['deploy','probe','transfer','once']) and out['pooled'][1]<=out['pooled'][0])
 return out
def streams():
 z=read('streams');grades=read('sg');out={};both=[]
 for i,role in enumerate(('rfl','ordinary')):
  c=Counter();events=[];points=[];tail=[];byblock=[]
  for x,y in zip(z,grades):
   arm=x['arms'][i];f=[];depf=depn=esc=opp=again=0;ok=[];ft=x['arms'][0][0]['log'][0]['y'];types=[k for k in (0,1) if not ft[k]]
   for j,b in enumerate(arm):
    assert b['src']==(arm[j-1]['durable'] if j else None)
    f.append(ledger(b,1536));c['commit']+=b['commit'];c['rev']+=b['rev'];c['pending']+=b['state']=='Provisional'
    for l in b['log']:
     k=l['k'];fail=l['y'] is not None and not l['y'][2];c[k+'_steps']+=l['n'];c[k+'_fail']+=fail;c[k+'_completed']+=l['y'] is not None
     if j<2:c['early_'+k+'_fail']+=fail
     if k=='deploy':depf+=fail;depn+=l['n']
     if k not in ('entry','review') and l['left']>=256:events.append(l)
    orig=y['data'][j][0];held=y['data'][j][1+i];hits=sum(a[2] for a in held);esc+=hits;ok.append(hits>=2)
    if j>=4:
     for a,h in zip(orig,held):
      for k in types:
       if not a[k]:opp+=1;again+=int(not h[k])
   cp=next((j+1 for j in range(2,8) if all(ok[j-2:j+1])),None);c['attained']+=cp is not None
   early=sum(f[:2]);whole=sum(f);c['early']+=early;c['total']+=whole;c['physical']+=8*1536;c['escapes']+=esc;c['opp']+=opp;c['again']+=again;tail.append(whole);byblock.append(f)
   points.append([early,whole,depf,depn,(cp or 8)*1536,esc/32,again,opp])
  M=np.array(points);both.append(M);out[role]=dict(counts=dict(c),steps_mean=M[:,4].mean(),escape=M[:,5].mean(),density=1000*c['deploy_fail']/c['deploy_steps'],tail=np.mean(sorted(tail)[-math.ceil(.1*len(tail)):]),worst=int(np.max(byblock)),blocks=np.sum(byblock,0).tolist(),calibration=calstats(events))
 R,O=both;assert np.array_equal(R[:,7],O[:,7])
 def density(A):
  p=A[:,2].sum()/A[:,3].sum()
  return (p+(A[:,2]-p*A[:,3])/A[:,3].mean())*1000
 d={k:mean_ci(x,7) for k,x in [('early',O[:,0]-R[:,0]),('whole',O[:,1]-R[:,1]),('density',density(O)-density(R)),('deploy_abs',O[:,2]-R[:,2]),('steps',O[:,4]-R[:,4]),('escape',R[:,5]-O[:,5])]}
 d['recurrence']=paired(list(zip(O[:,6]-R[:,6],R[:,7])),7);out['differences']=d
 out['direction_pass']=all(d[k]['point']>0 for k in ('early','whole','density','escape')) and d['steps']['point']>=0;out['passed']=bool(out['direction_pass'] and out['rfl']['calibration']['passed'])
 return out
def result():
 locks=[verify(k) for k in ('stage0_lock','seal','open_dev','finish')];assert all(a<b for a,b in zip(locks,locks[1:]));m=read('manifest')
 for k,name in [('wire','wire'),('short_samples','fit'),('mechanism','mechanism'),('streams','streams'),('memory','memory'),('mg','mechanism'),('sg','streams'),('tg','memory')]:
  data=read(k);assert [z['r'] for z in data]==m[name],k
  if k in ('sg','tg','mg'):assert (D/(k+'.json')).stat().st_mtime_ns>=locks[2]-1000000
 fit=read('short_fit');assert sum(a['steps'] for a in read('short_samples'))==fit['physical'];assert all(u['pre'] and u['sealed'] and u['closed'] and u['frames'] and u['tie'][0]<.95 for u in read('wire'))
 cal=checkcal();A=mech();B=memory();C=streams()
 return dict(status='STAGE0_PASS' if A['passed'] and B['passed'] and C['passed'] else 'STAGE0_NO_GO',wiring=read('wire'),fit=fit,locks=locks,calibration_counts=cal,mechanism=A,memory=B,learning=C,hashes={p.name:sha(p.name) for p in sorted(D.iterdir()) if p.suffix in ('.md','.py','.npz','.json') and p.name not in ('README.md','RESULTS.json')})
if __name__=='__main__':
 r=result()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)
 if (D/'RESULTS.json').exists():assert r==read('RESULTS')
 print('VERIFIED',r['status'])

