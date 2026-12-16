"""Independent v477 re-count: deliberately no policy, torch, or simulator imports."""
import json,sys,math,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.stats import t
from scipy.optimize import minimize
from detect477 import detect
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
 roles=['rfl','ordinary','scalar'];cl=['deploy','probe','transfer','once'];rs=read('manifest')['cal'];train=[];g=None
 for j in range(3):
  z=read('cal'+str(j));assert [x['r'] for x in z]==rs[96*j:96*(j+1)]
  for x in z:
   assert x['costs']==[12288]*3
   for role,rows in zip(roles,x['arms']): 
    for l in rows:
     p=l['raw']
     if g:
      a,b=g[role][l['cl']];s=min(.9999,max(.0001,p));p=1/(1+math.exp(-a-b*math.log(s/(1-s))))
     assert abs(p-l['prob'])<1e-6 and l['left']>=256
  if j==2:return {role:calstats([l for x in z for l in x['arms'][i]]) for i,role in enumerate(roles)}
  train+=z;g=read(['initial','cal'][j])
  for i,role in enumerate(roles):
   obs=[l for x in train for l in x['arms'][i]];idx=np.array([cl.index(l['cl']) for l in obs])
   x=np.array([l['raw'] for l in obs]).clip(.0001,.9999);x=np.log(x/(1-x));y=np.array([l['y'][2] for l in obs])
   def obj(w):
    v=w[0]+w[1]*x+w[2:][idx]
    return np.sum(np.logaddexp(0,v)-v*y)+2*(w[0]**2+(w[1]-1)**2)+8*w[2:]@w[2:]
   w=minimize(obj,[0.,1.,0.,0.,0.,0.],bounds=[(-3,3),(.25,2)]+[(-2,2)]*4).x
   assert np.allclose([g[role][k] for k in cl],np.c_[w[0]+w[2:],np.full(4,w[1])])
def ledger(b,H,scalar=False,book=None):
 L=b['log'];assert L[0]['k']=='entry' and sum(k['n'] for k in L)==H
 old=b['old'];fin=b['held'];opts=b['opts'];assert len(set(map(tuple,opts)))==len(opts)
 tcost=0;by=defaultdict(list);seen=False;tested=set();counts=defaultdict(lambda:[0]*4)
 for j,l in enumerate(L):
  assert 0<l['n']<=256 and (l['y'] is not None or j==len(L)-1)
  assert l['mem']==sum(u['y'] is not None for u in L[:j])
  if l['y'] is not None:assert len(l['fact'])==64
  if j:
   assert l['pointer']<l['mem'] and len(l['change'])==3
   assert l['left']==H-tcost;seen|=not scalar and l['y'] is not None and l['i']==old and l['rh']>=0
   if l['k']!='review':assert (l['i']==l['best'])==(l['k']=='deploy')
  if l['y'] is not None:tested.add(l['i'])
  tcost+=l['n'];by[l['t']].append(l)
 for a in by.values():
  if a[0]['k']=='review':
   assert len(a)==2 and a[1]['k']=='review' and a[0]['i']==old and a[1]['i']!=old
   counts[str(a[1]['i'])][2*a[0]['y'][2]+a[1]['y'][2]]+=1
  else:assert len(a)==1
 assert dict(counts)==b['pairs'] and seen==b['seen'] and (fin==old or fin in tested)

 assert b['encoded']==sum(l['y'] is not None for l in L)
 def raw(i,paired=False):
  return [l for l in L if l['i']==i and l['y'] and l['left']>=256 and (paired or l['k']!='review')]
 def rate(i):
  a=raw(i,True);return sum(1-l['y'][2] for l in a)/max(1,sum(l['n'] for l in a))
 ct=[v for i in (old,fin) for v in (len(raw(i)),sum(l['y'][2] for l in raw(i)))];assert ct==b['ct']
 rng=np.random.default_rng(477);cells=counts.get(str(fin))
 if cells:
  p=rng.dirichlet(np.array(cells)+.5,8192);delta=p[:,1]-p[:,2]
 else:
  n,x,m,y=ct;delta=rng.beta(y+.5,m-y+.5,8192)-rng.beta(x+.5,n-x+.5,8192)
 post=[(delta>.05).mean(),(np.abs(delta)<=.05).mean(),(delta<-.05).mean()];assert np.allclose(post,b['post'])
 sig=b['signatures'];sk=[sig[old],sig[fin]];assert b['sk']==sk and len(sig)==len(opts)
 assert all(t>=0 and a>=0 for _,t,a in b['groups'][1:])
 unit=[ct,cells or [],rate(old),rate(fin)]
 if book is None:book=[]
 records=[]
 if old!=fin and sk[0]!=sk[1] and (cells or min(ct[0],ct[2])):
  book.append((sk,unit));records=[u for tag,u in book if tag==sk]
 assert records==b['strata']
 joint=0
 if len(records)>1:
  rng=np.random.default_rng(477);ds=[]
  for (n,x,m,y),a,_,_ in records:
   if a:
    draws=rng.dirichlet(np.array(a)+.5,8192);ds.append(draws[:,1]-draws[:,2])
   else:ds.append(rng.beta(y+.5,m-y+.5,8192)-rng.beta(x+.5,n-x+.5,8192))
  joint=float((np.mean(ds,axis=0)>.05).mean())
 assert joint==b['joint']
 assert b['commit']==bool(joint>=.95 and b['risks'][fin]<=b['risks'][old] and rate(fin)<=rate(old) and sum(oldrate-newrate for _,_,oldrate,newrate in records)>=0)
 assert b['durable']==(opts[fin] if b['commit'] else b['src'] or opts[old])
 assert b['rev']==bool(b['src'] and opts[old][6]>=0 and opts[old][1:]!=opts[fin][1:] and seen and fin in tested)
 return sum(l['y'] is not None and not l['y'][2] for l in L)

def event(o,a):
 return [j for j in range(2) if not o['y'][2] and not a['y'][2] and o['when'][j]>=0 and a['y'][j] and a['n']>o['when'][j]]
def mech():
 z=read('mechanism');g=read('mg');key={x['r']:x for x in z};groups=[];modes=['full','summary','sealed','wrong','repeat']
 for x,y in zip(z,g):
  a=x['ans'];assert digest([x['pre'],x['qs'],x['trial']])==x['key'] and x['qs'][x['i']]==x['trial']
  if x['donor'] is not None:
   u=key[x['donor']];assert u['donor']==x['r'] and x['mapnum']!=u['mapnum']
   s=a['summary'];v=u['ans']['summary'];assert s[:3]==v[:3] and min(7,int(s[3]*8))==min(7,int(v[3]*8))
   assert x['pre']['summary'][2]==u['pre']['summary'][2] and (x['trial'][6]>=28)==(u['trial'][6]>=28)
   if x['r']<x['donor']:groups.append([x,u])
   assert bool(np.any(a['seq']))==bool(np.any(u['ans']['seq']))
  for name,arm in x['branch'].items():
   assert arm['key']==x['key'] and arm['charge']==x['truth']['n'] and arm['common']['q'] in x['qs'] and arm['free']['q'] in arm['menu']
   if name in ('summary','sealed'):assert arm['menu']==x['qs']
   view={'full':a,'summary':dict(a,seq=None,origin=[0,0],hit=0,local=0,k=0),'sealed':None,'repeat':x['rep']}
   if name=='wrong':
    s=np.array(a['seq']);s[:,6:13]=np.array(u['ans']['seq'])[:,6:13];view[name]=dict(a,seq=s.tolist())
   assert arm['visible']==digest(view[name])
   for q in arm['menu'][len(x['qs']):]:
    assert not view[name]['summary'][2] and q[4:7]==x['trial'][4:7] and q[7:] in x['other' if name=='repeat' else 'extra']
   for variant in ('common','free'):
    b=arm[variant];assert b['evidence']==digest([x['pre'],view[name]][b['episode']])
    assert b['i']==np.argmin(b['risk']) and arm['menu'][b['i']]==b['q']
  x['_ab']=np.array(y['ab']);assert x['search'][0]==x['b']
  x['_panels']=[{tuple(q):v for q,v in ls} for ls in y['data']]
 check=detect(groups);result=dict(detect=check,matched=2*len(groups),total=len(z))
 freq=np.mean([np.mean(np.array(u['targets'])[:,:,:3],axis=(0,1)) for u in read('short_samples')],axis=0);result['frequency']=freq.tolist()
 for variant in ('common','free'):
  c=Counter();errors=defaultdict(list);contrasts=defaultdict(list);allcnt=Counter()
  def hit(b,q):return int(not b['y'][2] and q['vs0']>=0 and q['y'][2])
  for x in z:
   for name,arm in x['branch'].items():
    q=tuple(arm[variant]['q']);b=tuple(x['b'])
    for pan in x['_panels']:
     allcnt[name+'_n']+=1;allcnt[name]+=hit(pan[b],pan[q])
  for pair in groups:
   hits=Counter();n=0
   for x in pair:
    if x['entry']['y'][2]:continue
    n+=4;c['roots']+=1;bt=tuple(x['b']);arms=x['branch'];trial=tuple(x['trial']);ps=x['_panels']
    c['legacy_partial']+=int(bool(event(x['entry'],x['truth'])))
    c['danger']+=x['event']!=None;c['first_act']+=x['first_div'][0]>=0
    assert all(t>=0 for t,a in x['groups'][1:])
    c['no_menu']+=not x['i'];c['proposals']+=len(x['qs'])-1;c['unique_first']+=len(set(map(tuple,x['groups'][1:])))
    evt=bool(x['event'] and x['first_div'][0]>=0 and not x['truth']['y'][2] and x['truth']['at']<0 and x['truth']['n']>x['event'][0]+8)
    for pan in ps:
     o=pan[bt];aa=pan[trial];active=aa['vs0']>=0;c['first_new_tape']+=active
     errors['activation'].append((x['act']-active)**2)
     if active and o['at']>=0:
      errors['repair'].append((x['repair']-int(aa['at']<0 and aa['n']>o['at']+8))**2)
      c['repair_trials']+=1
    c['observed_partial']+=int(bool(evt));c['first_fail']+=1-x['truth']['y'][2]
    aa=x['_ab'];f=aa[:4].sum(0);v=aa[4:].sum(0);winner=int(f.argmax());w=tuple(x['search'][winner])
    c['confirmed']+=int(f[winner]>f[0] and v[winner]>v[0])
    c['search_confirm']+=int(v[winner]);c['baseline_confirm']+=int(v[0])
    c['search_escape']+=sum(p[w]['y'][2] for p in ps);c['baseline']+=sum(p[bt]['y'][2] for p in ps)
    full=arms['full'][variant];repeat=arms['repeat'][variant];same=lambda l:sum(p[tuple(l['q'])]['y'][2] for p in ps)
    if full['pred'] and repeat['pred'] and same(full)==same(repeat):
     c['repeat_ties']+=1;c['false_flip']+=full['pred']!=repeat['pred']
    for name,arm in arms.items():
     a=arm[variant];q=tuple(a['q']);c[name+'_different']+=a['q']!=full['q'];c[name+'_uncertain']+=not a['pred']
     c[name+'_composed']+=q[-1]>=0;c[name+'_offered']+=len(arm['menu'])>len(x['qs'])
     c[name+'_code_'+str(q[6])]+=1;syn=prev=cond=0
     for p in ps:
      o,l,b=p[bt],p[trial],p[q];h=hit(o,b);hits[name]+=h;c[name]+=h;c[name+'_escape']+=b['y'][2]
      errors[name].append((np.asarray(a['probs'])-b['y'])**2);errors[name+'_frequency'].append((freq-b['y'])**2)
      if evt:
       c[name+'_partial_hits']+=h;c[name+'_partial_caught']+=1-b['y'][2]
      if q[9]<0:continue
      u=p[bt[:4]+q[7:]+(-1,-1,-1)]
      dual=min(b['vsA'],b['vsB'])>=0
      c[name+'_both_fired']+=dual
      terminal=not o['y'][2] and not l['y'][2] and not u['y'][2] and b['y'][2]
      c[name+'_four_terminal']+=int(terminal)
      repair=evt and not o['y'][2] and o['at']>=0 and not l['y'][2] and l['vs0']>=0 and l['at']<0 and l['n']>o['at']+8
      c[name+'_repeated_repair']+=int(repair)
      if not repair or not b['y'][2]:continue
      if u['y'][2] and u['bypass'] and b['bypass'] and 0<=u['vs0']<o['at'] and 0<=b['vsA']<o['at']:prev+=1
      if terminal and dual:
       if u['vs0']>=0:syn+=1
       else:cond+=1
     c[name+'_conditional']+=cond;c[name+'_conditional_roots']+=cond>0;c[name+'_prevention_roots']+=prev>0
     c[name+'_synergy']+=syn;c[name+'_prevention']+=prev;c[name+'_synergy_roots']+=syn>0;c[name+'_twice']+=syn>=2
   c['active_pairs']+=int(n>0)
   for name in modes[1:]:contrasts[name].append((hits['full']-hits[name],n))
  gain=c['search_escape']-c['baseline']
  result[variant]=dict(tallies=dict(c),capture_fraction=(c['full_escape']-c['baseline'])/gain if gain>0 else None,all_roots=dict(allcnt),contrasts={k:paired(v,4) for k,v in contrasts.items()},brier={k:np.mean(v,0).tolist() for k,v in errors.items()})
 a=result['free'];c=Counter(a['tallies'])
 result['checks']=dict(activation=c["first_act"]>=.60*c["roots"],matching=len(groups)*2>=.5*len(z) and c['active_pairs']>=64,confirmed=c['confirmed']>=40,relative=(a['capture_fraction'] or 0)>=.20,contrasts=all((a['contrasts'][k]['point'] or 0)>0 for k in ('summary','sealed','wrong')),audit=check.get('two_sided',1)<=.60,repeat=bool(c['repeat_ties'] and c['false_flip']/c['repeat_ties']<=.10),synergy=c['full_synergy_roots']>=8,brier=bool(np.all(np.array(a['brier']['full'])<=a['brier']['full_frequency'])))
 result['passed']=all(result['checks'].values())
 return result
def memory():
 data=read('memory');grades=read('tg');out={};srcs=0
 books={};series={};rep=defaultdict(list);cnt=Counter()
 for x in data:
  h=[];ledger(x['source'],3072,book=h);srcs+=x['source']['commit'];books[x['r']]=h;series[x['r']]=h.copy()
 for j,name in enumerate(('stable','change','repeat1','repeat2','repeat3','repeat_change')):
  c=Counter();gain=[];pre=[];strict=[];diff=[];probs=[];recs=[]
  for x,g in zip(data,grades):
   a,b=x['br'][j];fa=ledger(a,1536,book=books[x['r']].copy() if j<2 else series[x['r']]);fb=ledger(b,1536);diff.append(fb-fa)
   assert a['src']==(x['source']['opts'][x['source']['held']] if j<=2 else x['br'][j-1][0]['durable']) and b['src']==a['src'] and a['opts'][a['old']]==b['opts'][b['old']]
   q=g['br'][j]['qs'];old=a['opts'][a['old']];end=a['opts'][a['held']];o=q.index(old);h=q.index(end);clean=q.index(b['opts'][b['held']])
   u,v,w=np.array(g['br'][j]['panels'])[:,:,:,2].mean(1);probs.append(w[h]-w[clean]);c['reused']+=int(o==h and old[6]>=0 and a['seen']);c['commits']+=a['commit'];c['trials']+=sum(l['k']=='review' for l in a['log'])//2
   c['clear_fail']+=fb;c['memory_fail']+=fa;c['all_strict']+=a['rev'];c['provisional']+=a['state']=='Provisional'
   c['comparable']+=bool(a['strata']);c['multi']+=len(a['strata'])>=2;c['support2']+=int(min(a['ct'][::2])>=2 and a['old']!=a['held'])
   if 2<=j<=4:rep[x['r']].append([fb-fa,float(w[h]-w[clean])])
   if old[6]<0:continue
   c['near_replay']+=int(max(abs(old[i]-a['src'][i]) for i in (4,5))<=2)
   c['carried']+=1;alts=[k for k,l in enumerate(q) if l[0]==old[0] and k!=o]
   if not alts:continue
   winner=max(alts,key=lambda k:u[k]);inv=bool(u[winner]-u[o]>=.25 and v[winner]-v[o]>=.25);good=bool(u[o]>=max(u[alts]) and v[o]>=max(v[alts]))
   c['verified_good']+=good;c['good_replaced']+=good and a['commit'];c['harmful']+=int(good and a['commit'] and w[h]<w[o]);c['invalid']+=inv
   triggered=any(l['i']==a['old'] and l['rh']>=0 for l in a['log'])
   c['partial_only_trigger']+=int(triggered and not a['seen'])
   delta=float(w[h]-w[o]);early=bool(h!=o and not triggered);flag=bool(a['rev'] and any(l['i']==a['old'] and l['rh']>=0 and l['y'] and not l['y'][2] for l in a['log']))
   gain.append((delta if inv else 0,int(inv)));pre.append((delta if inv and early else 0,int(inv)));strict.append((delta if inv and flag else 0,int(inv)))
   if inv:
    c['strict_failure']+=int(flag and any(l['i']==a['old'] and l['rh']>=0 and l['y'] and not l['y'][2] for l in a['log']));c['improved']+=delta>0;c['prevent']+=early;c['prevent_plus']+=early and delta>0;c['strict']+=flag;c['strict_plus']+=flag and delta>0;c['local_kept']+=flag and end[0]==old[0]
   if inv:
    c['invalid_old_escape']+=int(4*w[o]);c['invalid_final_escape']+=int(4*w[h]);c['invalid_clear_escape']+=int(4*w[clean])
    c['strict_failure_positive']+=int(flag and delta>0 and any(l['i']==a['old'] and l['rh']>=0 and l['y'] and not l['y'][2] for l in a['log']))
  out[name]=dict(counters=dict(c),invalid_gain=paired(gain,32),prevent_gain=paired(pre,32),strict_gain=paired(strict,32),vs_clear_fail=mean_ci(diff,32),vs_clear_escape=mean_ci(probs,32))
 a=Counter(out['stable']['counters']);b=Counter(out['change']['counters']);out['source_commits']=srcs
 out['rewrite_roots']=sum(x['source']['commit'] or any(a['commit'] for a,_ in x['br']) for x in data)
 vec=np.array(list(rep.values()))
 assert vec.shape==(len(data),3,2)
 out['stable_series']=dict(fail=mean_ci(vec[:,:,0].sum(1),32),escape=mean_ci(vec[:,:,1].mean(1),32))
 out['checks']=dict(invalid=b['invalid']>=24,gains=all((out['change'][k]['point'] or 0)>0 for k in ('invalid_gain','prevent_gain','strict_gain')),safe=a['verified_good']>=32 and a['harmful']/a['verified_good']<=.05,rewrite=out['rewrite_roots']>=12,stable_fail=out['stable_series']['fail']['point']>0,stable_escape=out['stable_series']['escape']['point']>0)
 out['passed']=all(out['checks'].values())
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
 for i,role in enumerate(('rfl','ordinary','scalar','fixed')):
  c=Counter();events=[];points=[];tail=[];byblock=[]
  for x,y in zip(z,grades):
   book=[];arm=x['arms'][i];hp=0;f=[];depf=depn=esc=opp=again=0;ok=[];ft=x['arms'][0][0]['log'][0]['y'];types=[k for k in (0,1) if not ft[k]]
   for j,b in enumerate(arm):
    if role=='fixed':
     assert len(b['opts'])==1 and sum(l['n'] for l in b['log'])==1536 and b['encoded']==sum(l['y']!=None for l in b['log'])
     f.append(sum(bool(l['y'] and not l['y'][2]) for l in b['log']));c['encoded']+=b['encoded']
    else:
     assert b['src']==(arm[j-1]['durable'] if j else None)
     f.append(ledger(b,1536,role=='scalar',book));c['encoded']+=b['encoded'];c['commit']+=b['commit'];c['rev']+=b['rev'];c['pending']+=b['state']=='Provisional'
    if b['opts'][b['held']][-1]>=0:c['held_combo']+=1
    if b.get('commit'):
     c['commit_old_once']+=b['ct'][0]==1
     c['commit_from_local_only']+=b['opts'][b['old']][6]<0
    for l in b['log']:
     k=l['k'];fail=l['y'] is not None and not l['y'][2];c[k+'_steps']+=l['n'];c[k+'_fail']+=fail;c[k+'_completed']+=l['y'] is not None
     if j<2:c['early_'+k+'_fail']+=fail
     if k=='deploy':depf+=fail;depn+=l['n']
     c['inherited']+=l.get('inherit',0)>0;c['inherited_fail']+=int(l.get('inherit',0)>0 and fail);c['added']+=len(l.get('new',[]));c['combo_complete']+=int(l['y']!=None and b['opts'][l['i']][9]>=0)
     if role!='fixed' and k not in ('entry','review') and l['left']>=256:events.append(l)
    orig=y['data'][j][0];held=y['data'][j][1+i];hits=sum(a[2] for a in held);esc+=hits;ok.append(hits>=2)
    if y['pressure'][j]:hp+=hits
    if role=='fixed':assert orig==held
    if j>=4:
     for a,h in zip(orig,held):
      for k in types:
       if not a[k]:opp+=1;again+=int(not h[k])
   cp=next((j+1 for j in range(2,8) if all(ok[j-2:j+1])),None);c['attained']+=cp is not None
   early=sum(f[:2]);whole=sum(f);c['early']+=early;c['total']+=whole;c['physical']+=8*1536;c['escapes']+=esc;c['opp']+=opp;c['again']+=again;tail.append(whole);byblock.append(f)
   assert sum(y['pressure'])==4
   c['hp']+=hp;points.append([early,whole,depf,depn,(cp or 8)*1536,esc/32,again,opp,hp/16])
  M=np.array(points);both.append(M);out[role]=dict(counts=dict(c),steps_mean=M[:,4].mean(),escape=M[:,5].mean(),density=1000*c['deploy_fail']/c['deploy_steps'],tail=np.mean(sorted(tail)[-math.ceil(.1*len(tail)):]),worst=int(np.max(byblock)),blocks=np.sum(byblock,0).tolist(),calibration=calstats(events) if events else None)
 R,O,S,F=both;assert np.array_equal(R[:,7],O[:,7])
 def density(A):
  p=A[:,2].sum()/A[:,3].sum()
  return (p+(A[:,2]-p*A[:,3])/A[:,3].mean())*1000
 d={k:mean_ci(x,8) for k,x in [('early',O[:,0]-R[:,0]),('whole',O[:,1]-R[:,1]),('density',density(O)-density(R)),('deploy_abs',O[:,2]-R[:,2]),('steps',O[:,4]-R[:,4]),('escape',R[:,5]-O[:,5]),('pressure',R[:,8]-O[:,8])]}
 d['recurrence']=paired(list(zip(O[:,6]-R[:,6],R[:,7])),8);out['differences']=d
 out['direction_pass']=all(d[k]['point']>0 for k in ('early','whole','density','escape','pressure')) and d['steps']['point']>=0 and d['recurrence']['point']>=0;out['passed']=bool(out['direction_pass'] and out['rfl']['calibration']['passed'])
 return out
def result():
 locks=[verify(k) for k in ('stage0_lock','seal','open_dev','finish')];assert all(a<b for a,b in zip(locks,locks[1:]));m=read('manifest')
 for name in ('mechanism','memory','streams'):
  assert (D/(name+'.json')).stat().st_mtime_ns<=locks[1]+1000000
 for k,name in [('wire','wire'),('short_samples','fit'),('mechanism','mechanism'),('streams','streams'),('memory','memory'),('mg','mechanism'),('sg','streams'),('tg','memory')]:
  data=read(k);assert [z['r'] for z in data]==m[name],k
  if k in ('sg','tg','mg'):assert (D/(k+'.json')).stat().st_mtime_ns >=locks[2]-1000000
 fit=read('short_fit');assert sum(a['steps'] for a in read('short_samples'))==fit['physical'];assert all(u['pre'] and u['sealed'] and u['closed'] and u['frames'] and u['tie'][0]<.95 for u in read('wire'))
 dual=read('dual');assert [x['r'] for x in dual]==m['wire'] and all(min(x[k][0] for k in ('vs_a','vs_b','vs_o'))>=0 for x in dual)
 cal=checkcal();A=mech();B=memory();C=streams()
 C['passed']=bool(C['passed'] and cal['rfl']['passed'])
 assert all(m[k]==list(range(int(base*10**12),int(base*10**12)+n)) for k,base,n in [('wire',3310,8),('fit',3320,768),('cal',3330,288),('mechanism',3340,512),('memory',3350,384),('streams',3360,192)])
 for i in ('rfl','ordinary'):
  model=np.load(D/('short_'+i+'.npz'));assert sum(model[k].size for k in model.files)==fit['parameters']
 assert all(w['beta_tie'][0]<.95 for w in read('wire'))
 return dict(status='STAGE0_PASS' if A['passed'] and B['passed'] and C['passed'] else 'STAGE0_NO_GO',dual=dual,wiring=read('wire'),fit=fit,locks=locks,calibration_validation=cal,mechanism=A,memory=B,learning=C,hashes={p.name:sha(p.name) for p in sorted(D.iterdir()) if p.suffix in ('.md','.py','.npz','.json','.cpp','.dll') and p.name not in ('README.md','RESULTS.json')})
if __name__=='__main__':
 r=result()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)
 if (D/'RESULTS.json').exists():assert r==read('RESULTS')
 print('VERIFIED',r['status'])
