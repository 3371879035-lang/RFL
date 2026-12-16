"""Reconstruct monetary-equivalent failures, independent-winner fits, seven-slot sets and outcomes. No simulator or learner."""
from audit500 import raw,read,ci,chain,check
from verifyA import budget,verify_episode,traincheck
from verifyP import replay
from collections import Counter
import numpy as np

def sig(v,b):
 r,j,lo,hi,d=b
 ix=tuple(t for t,(x,a,u) in enumerate(zip(v['state'],v['request'],v['submitted'])) if r==a and d!=u and lo<=(*x,t)[j]<=hi)
 pressure=[x[5]-x[2] if v['bit']==2 else x[0]+x[4] for x in v['state']]
 median=sorted(pressure)[len(pressure)//2]
 cells={(int(pressure[t]>=median)+2*int((d>v['submitted'][t])==(v['bit']==2))+4*int(2*t>=len(pressure))) for t in ix}
 return ix[0],d,j,ix,cells
def select7(v,pool,score,table):
 keys=[sig(v,q[1]) for q in pool]
 base=np.exp(-np.logaddexp(0.,-score.astype(float)));chosen=[]
 for _ in range(7):
  j=int(base.argmax());chosen.append(j)
  t,y,l,I,occupied=keys[j]
  for i,(u,b,k,J,cells) in enumerate(keys):
   code=4 if b==y and J==I else 3 if b==y and u==t else 2 if u==t else 1 if b==y else 0
   j0=code*2+int(k==l)
   if len(table)==30:j0=j0*3+(2 if cells<=occupied else int(bool(cells&occupied)))
   base[i]*=1-table[j0]
  base[chosen]=-1
 return chosen,keys
def contrast(vals):
 return ci(vals) if len(vals)>1 else dict(n=len(vals),mean=np.mean(vals) if len(vals) else None)
def idx(sig0,S):
 t,d,k,ix,C=sig0
 def match(s):
  h,b,j,u,_=s
  l=4 if b==d and u==ix else 3 if t==h and b==d else 2 if t==h else 1 if b==d else 0
  return 2*l+int(k==j)
 reached=set().union(*(x[-1] for x in S))
 return 30*((len(S)-1)//2)+3*max(map(match,S))+(2 if C<=reached else int(not C.isdisjoint(reached)))
def marginal(m):
 from audit500 import sha
 a=check('marginal.seal');b=read('marginal.open');end=check('marginal.finish')
 assert a<=b['time']<end and b['seal']==sha('marginal.seal')
 rows=raw('marginal.plan');scores=raw('marginal.grade')
 hist=np.zeros((90,2));hits=total=menus=roots=0;mass=0.
 for r,g,t in zip(m['marginal'],rows,scores,strict=True):
  assert g['r']==r
  if t is None:continue
  menus+=1;roots+=int(any(t));w=g['w'].astype(float)
  assert len(t)==32 and len(g['seq'])==8
  mass+=32*(1/(1+np.exp(-np.clip(w,-30,30)))).sum()
  if not any(t):continue
  keys=[sig(g['v'],x[1]) for x in g['pool']]
  for I in t:
   hits+=len(I)
   if not I:continue
   for seq in g['seq']:
    assert len(set(seq))==len(seq)==6
    for length in range(1,7):
     selected=seq[:length]
     unseen=int(not set(selected).intersection(I))
     S=[keys[j] for j in selected]
     for j in I:
      if j not in selected:hist[idx(keys[j],S),unseen]+=.125
 table=read('marginal.json')
 assert np.array_equal(hist,table['counts']) and hits==table['hits'] and np.isclose(min(1,hits/mass),table['scale'])
 for k,p in enumerate(table['survival']):
  a,b=hist[k%30::30].sum(0)
  assert np.isclose(p,(hist[k,1]+(b+.5)/(a+b+1))/(hist[k].sum()+1))
 return dict(menus=menus,hit_roots=roots,hit_actions=hits,scale=table['scale'])
def sequential(v,pool,w):
 data=read('marginal.json')
 keys=[sig(v,q[1]) for q in pool]
 first=1/(1+np.exp(-np.clip(w.astype(float),-30,30)))*data['scale']
 S=[];chosen=[]
 for _ in range(7):
  est=first.copy()
  if S:est*=np.array([data['survival'][idx(x,S)] for x in keys])
  est[chosen]=-np.inf
  k=int(est.argmax());S.append(keys[k]);chosen.append(k)
 return chosen,keys
def isolation(plan):
 out=[]
 for i in [0,1]:
  d=Counter()
  for pair in plan:
   g=pair[i];diverged=paid_before=False
   for block,ablation,rows in zip(g['blocks'],g['free'],g['rights'],strict=True):
    log=block['log'];has=any(z[2] for z in log)
    d['unpaid_blocks']+=int(not has)
    if not diverged and log!=ablation['log']:
     d['false_first']+=int(not paid_before and not has)
     d['first_paid']+=int(not paid_before and has)
     diverged=True
    if not has and log!=ablation['log'] and paid_before:d['later_history_diff']+=1
    paid_before|=has
    fault=False
    for (q,v,p),(Q,test) in zip((s for s in log if not s[2]),rows,strict=True):
     d['steps']+=1
     (left,p0),(right,p1)=test
     err=(left!=right or left!=(q,False) or not np.array_equal(p0,p1))
     if p0 is not None:
      cost=p0[:,9].copy();cost[0]=0;cost[p0[:,2]<p0[0,2]]=-np.inf
      err|=Q[int(cost.argmax())]!=q
      d['scored']+=1
     fault|=err;d['violations']+=int(err)
    d['bad_blocks']+=int(fault and not has)
  out.append(dict(d))
 return out
def covers(m):
 data=raw('axes.pkl');assert [x[0] for x in data]==m['ceiling']+read('extra.json')
 cnt=np.zeros((3,30,2),int);ax=np.zeros((2,3),int)
 for _,stats,items in data:
  for k,n in stats:cnt[k]+=n
  for i,n,h in items:ax[i-1]+=[int(n>0),n,h]
 table=read('coverage.json')
 assert np.array_equal(cnt,table['counts'])
 for z in (1,2):
  base=cnt[z].reshape(10,3,2).sum(1)
  prior=(base[:,1]+.5)/(base.sum(1)+1)
  assert np.allclose(prior,table['baseline'][str(z)])
  assert np.allclose(table['table'][str(z)],(cnt[z,:,1]+np.repeat(prior,3))/(1+cnt[z].sum(1)))
 cases=raw('T.cover');scores=raw('T.cgrade');assert [h['r'] for h in cases]==m['cover_test']
 temp=float(np.load('r.npz')['temp'])
 rows=[];first=Counter();origins=Counter();end=Counter()
 for h,proof in zip(cases,scores,strict=True):
  o=h['o'];origins[o['bit']]+=1
  if o['bit']!=0:assert not proof;continue
  a=h['a'];v=h['receipt'];opts,p=h['first'];assert a==opts[p.argmax()]
  first[str(a)]+=1;end[v['bit']]+=1
  verify_episode(o,());verify_episode(v,a)
  if not proof:
   assert v['bit'] not in (1,2) or v['executed']==o['executed']
   continue
  assert v['bit'] in (1,2) and len(proof)==32
  pool,w=h['second'];chosen,keys=sequential(v,pool,w)
  assert chosen==h['coverage'] and len(set(chosen))==7 and all(q[:1]==a for q in pool)
  top=np.argsort(-w,kind='stable')[:7].tolist()
  old,_=select7(v,pool,w,table['table'][str(v['bit'])])
  term=h['terminal'];menu=term['menu']
  assert menu==list(dict.fromkeys([a,()]+[q for j in chosen for q in [pool[j][1:],pool[j]]]))
  pred=term['raw'];value=pred[:,9].copy();value[0]=0;value[pred[:,2]<pred[0,2]]=-np.inf
  assert term['ref']==value.argmax()
  pro=1/(1+np.exp(-np.clip(pred[:,2]/np.float32(temp),-30,30)))
  utility=pro-pro[0]
  assert term['pick']==utility.argmax()
  best=menu[term['pick']]
  groups=lambda ids:len(set(keys[i][:2] for i in ids))
  row=dict(root=h['r'],axis=v['bit'],n=len(pool),replica=0,oracle=0,base=0,cover=0,ng0=groups(top),ng1=groups(chosen),ng2=groups(old),legacy=0,ref=0,pick=0,ref_AB=int(len(menu[term['ref']])==2),pick_AB=int(len(menu[term['pick']])==2),wins=[0,0],AO=[0,0],pred=pro[:2].tolist(),netRH=[0,0],choice=("A" if best==a else "O" if not best else "AB" if len(best)==2 else "B"),hit_ids=[])
  for tape,f in enumerate(proof,701):
   row['replica']+=int(0 in f['a']);hit=f['wins'].get(0,[])
   for ei,key in enumerate(('ref','pick')):
    trials=f['decisions'][key];u=menu[term[key]]
    for q,obs in zip(((),a,u[1:],u),trials,strict=True):verify_episode(obs,q)
    yy=[obs['bit'] for obs in trials]
    row['wins'][ei]+=int(yy[3]==3)
    if ei:
     row['AO'][0]+=int(yy[1]==3);row['AO'][1]+=int(yy[0]==3)
     row['netRH'][0]+=int(yy[1]!=3 and yy[3]==3)
     row['netRH'][1]+=int(yy[1]==3 and yy[3]!=3)
    def diff(x,y):return any(g!=b for g,b in zip(trials[x]['executed'],trials[y]['executed']))
    strict=len(u)==2 and yy[0]==0 and yy[1] in (1,2) and yy[2]!=3 and yy[3]==3 and all(diff(j,k) for j,k in ((0,1),(0,2),(1,3),(2,3)))
    assert strict==(len(u)==2 and pool.index(u) in hit)
    row[key]+=int(strict)
    if strict and key=='pick':row['hit_ids'].append(tape)
   if not hit:continue
   row['legacy']+=int(not set(old).isdisjoint(hit))
   assert 0 in f['a'] and f['possible'] and f['o'][0]==0
   i,j,vs=f['examples'];assert i==0 and j in hit
   for v0,u in zip(vs,[(),a,pool[j][1:],pool[j]]):replay(v0,u)
   assert vs[0]['bit']==0 and vs[1]['bit'] in (1,2) and vs[2]['bit']!=3 and vs[3]['bit']==3
   for i,j in ((0,1),(0,2),(1,3),(2,3)):assert any(a!=b for a,b in zip(vs[i]['executed'],vs[j]['executed']))
   row['oracle']+=1
   row['base']+=int(not set(top).isdisjoint(hit));row['cover']+=int(not set(chosen).isdisjoint(hit))
  rows.append(row)
 def totals(z):
  return dict(n=len(z),groups=[sum(r[k] for r in z) for k in ('ng0','ng1','ng2')],tapes=[sum(r[k] for r in z) for k in ('replica','oracle','base','cover','legacy','ref','pick')],roots=[sum(r[k]>0 for r in z) for k in ('replica','oracle','base','cover','legacy','ref','pick')])
 from scipy.stats import binomtest
 plus=sum(x['pick']>0 and not x['ref'] for x in rows)
 minus=sum(x['ref']>0 and not x['pick'] for x in rows)
 exact=binomtest(plus,plus+minus,.5,alternative='greater').pvalue if plus+minus else 1.
 def decision(group):
  if not group:return dict(n=0)
  actual=np.array([x['AO'] for x in group]);belief=np.array([x['pred'] for x in group])
  gain=np.array([x['wins'][1]-x['AO'][0] for x in group])
  return dict(n=len(group),AO=actual.sum(0),pred=belief.mean(0),AOdiff=contrast((actual[:,0]-actual[:,1])/32),
   wins=np.array([x['wins'] for x in group]).sum(0),rescue_harm=np.array([x['netRH'] for x in group]).sum(0),gain=gain.sum(),change=contrast(gain/32))
 choices=Counter(x['choice'] for x in rows)
 return dict(anchored=decision(rows),choices=dict(choices),rollback=decision([x for x in rows if x['choice']=='O']),conditional=decision([x for x in rows if x['cover']]),exact=exact,discordant=[plus,minus],order='replica,oracle,independent,complementary,old_coverage,ref,pick',training_axes=ax,entry=dict(origins),first=dict(first),after=dict(end),local=totals(rows),timely=totals([r for r in rows if r['axis']==1]),intact=totals([r for r in rows if r['axis']==2]),groups=contrast([r['ng1']-r['ng0'] for r in rows]),retention=contrast([int(r['cover']>0)-int(r['base']>0) for r in rows]),details=rows)
def verify_w(w,y,coef,n):
 ix=w['k'];assert ix==1+w['scores'][1:].argmax() and w['d']==w['deploy'].argmax()
 assert 28<=w['h']<84 and len(w['x'])==168
 assert w['x'][0]==(w['k']==w['d']) and w['x'][28]==w['scores'][ix]
 pr=np.array([w['scores'][ix],0]) if coef is None else coef[0]+w['x']@coef[1:]
 if coef is not None and n==4:
  pilot=np.load('pilot.npy',mmap_mode='r');q=pilot[0]+w['x']@pilot[1:]
  cells=read('final.json')
  cell=np.searchsorted(cells['cut'],min(q[0],q[0]-q[1]))
  ab,ac=pr+cells['cells'][cell]['step']
  pr=np.array([ac,ac-ab])
 assert np.allclose(pr,w['values']) and abs(pr[0]-max(pr[1],0)-w['price'])<1e-7
 assert y.shape==(n,3,5) and np.all(y[:,:,3]==0) and np.all(y[:,0,2]==1) and np.all(y[:,2,2]==0)
 assert np.all(y>=0) and np.all(y[:,0,1]<y[:,1,1]) and np.all(y[:,1,1]==y[:,2,1])
 cost=(y[:,:,0]+y[:,:,4]).mean(0)
 return cost[2]-cost[:2]
def fits(m):
 check('value.lock')
 report={};coef=None
 for file,key,target_file,n in [('offer','value_fit','pilot',2),('pilot','value_cal','final',3)]:
  ds=raw(file+'.pkl');x=[];y=[];fold=[];ids=[]
  for i,(r,group) in enumerate(zip(m[key],ds,strict=True)):
   assert [a['name'] for a in group]==['r','s']
   for g in group:
    assert g['r']==r;budget(g)
    for _,w,roll in g['records']:
     ids.append(i);fold.append(i%4);x.append(w['x']);y.append(verify_w(w,roll,coef,n))
  x=np.stack(x);y=np.array(y);fold=np.array(fold);report[key]=dict(n=len(y),mean=y.mean(0))
  if coef is None:
   def fit(ix,reg):
    mu=x[ix].mean(0);sc=x[ix].std(0).clip(.02);z=(x[ix]-mu)/sc
    v=np.linalg.solve(z.T@z+reg*np.eye(z.shape[1]),z.T@y[ix])/sc[:,None]
    return np.vstack([y[ix].mean(0)-mu@v,v])
   mse={}
   for lam in (10,100,1000,10000):
    pred=np.zeros_like(y)
    for f in range(4):
     w=fit(fold!=f,lam);pred[fold==f]=w[0]+x[fold==f]@w[1:]
    mse[lam]=np.mean((pred-y)**2)
   coef=fit(fold>=0,min(mse,key=mse.get));report[key]['oof']=mse
  else:
   p=x@coef[1:]+coef[0]
   truth=np.c_[y[:,0]-y[:,1],y[:,0]]
   pre=np.c_[p[:,0]-p[:,1],p[:,0]]
   baseline=coef.copy()
   fits=[]
   for j in range(2):
    f=np.c_[np.ones(len(y)),pre[:,j],x[:,0]]
    r=np.diag([0.,1.,20.]);a,b,c=np.linalg.solve(f.T@f+r,f.T@truth[:,j]+r[:,1])
    col=baseline[:,0]-baseline[:,1] if j==0 else baseline[:,0]
    coef[:,j]=b*col;coef[0,j]+=a;coef[1,j]+=c;fits.append([a,b,c])
   h=read('final.json');edges=np.quantile(pre.min(1),np.arange(1,5)/5)
   assert np.allclose(h['fit'],fits) and np.allclose(h['cut'],edges)
   res=truth-np.c_[np.ones(len(x)),x]@coef
   bounds=[];steps=[]
   for j,b in enumerate(h['cells']):
    mask=np.searchsorted(edges,pre.min(1))==j
    rows=res[mask];mu=rows.mean(0);root=np.array(ids)[mask];roots=np.unique(root)
    sums=np.array([np.bincount(root,weights=col)[roots] for col in (rows-mu).T])
    se=sums.std(axis=1,ddof=1)*np.sqrt(len(roots))/len(rows)
    penalty=mu/(1+len(ds)/(5*len(roots)))-se
    assert len(rows)==b['n'] and len(roots)==b['streams'] and np.allclose(se,b['se'])
    bounds.append(truth[mask].mean(0)-mu+penalty);steps.append(penalty)
   for j,b in enumerate(h['cells']):
    target=np.min(bounds[j:],axis=0)
    assert np.allclose(b['original'],bounds[j]) and np.allclose(b['monotone'],target)
    assert np.allclose(b['step'],steps[j]+target-bounds[j])
   report[key]['cal']=h
  assert np.allclose(coef,np.load(target_file+'.npy'),atol=1e-7)
 return report,coef
def bills(m,coef):
 plan=raw('T.plan');scores=raw('T.grade');result={}
 for idx,name in enumerate(('r','s')):
  arr=[];tr=[];opps=[]
  for r,group,score in zip(m['value_test'],plan,scores,strict=True):
   g=group[idx];assert g['r']==r and g['name']==name
   _,a,steps,_=budget(g);_,b,free,_=budget(dict(blocks=g['free']));assert free==0
   jset=[j for j,b0 in enumerate(g['blocks']) if any(t[2] for t in b0['log'])]
   assert jset==[it[0][1] for it in g['records'] if it[2]['price']>0]
   assert [it[0][1] for it in g['records']]==[j for j,h in enumerate(g['blocks']) if h['actions']]
   diff=[]
   for (c,attrs,w),roll in zip(g['records'],score[idx],strict=True):
    log=g['blocks'][c[1]]['log'];q=log[len(attrs['log'])]
    assert attrs['log']==log[:len(attrs['log'])] and attrs['right'] and attrs['left']==w['h']
    paid=w['price']>0
    assert c[0]==r and q[0]==w['Q'][w['k' if paid else 'd']] and q[2]==paid
    net=verify_w(w,roll,coef,4)
    opps.append(dict(stream=r,j=c[1],paid=paid,offer=w['price'],q=w['values'],actual=net))
    if not paid:continue
    diff.append(net)
    assert len(c)==4 and (c[1]<7 or not roll[:,:,4].any())
    cur=roll[:,:,0].mean(0);next_cost=roll[:,:,4].mean(0)
    arr.append(dict(r=r,j=c[1],same=int(w['k']==w['d']),mean=w['scores'][1:].mean(),quoted=w['values'],actual=net,current=cur,carry=next_cost,combo=len(q[0])==2,late=roll[:,1,2].mean()))
   tr.append(dict(root=r,loss=sum(a),direct=sum(b),cost=steps,n=len(diff),net=sum((x[0] for x in diff)),defer=sum((x[0]-x[1] for x in diff)),actions=dict(Counter(x for b0 in g['blocks'] for x in b0['actions']))))
  def totals(x):
   out=dict(n=len(x),late=sum(v['late'] for v in x))
   for key,k in [('quoted',2),('actual',2),('current',3),('carry',3)]:out[key]=sum((v[key] for v in x),np.zeros(k))
   out['A_vs_B']=out['actual'][0]-out['actual'][1];out['A_vs_C']=out['actual'][0]
   return out
  def bins(rows,num):
   if not rows:return []
   rows=sorted(rows,key=lambda x:x['offer'])
   stats=[]
   for cell in np.array_split(np.arange(len(rows)),min(len(rows),num)):
    z=[rows[i] for i in cell]
    def delta(key):
     v=np.array([t[key] for t in z])
     return np.array([v[:,0]-v[:,1],v[:,0]]).sum(1)
    stats.append(dict(n=len(z),bought=sum(bool(t['paid']) for t in z),low=z[0]['offer'],high=z[-1]['offer'],pred=delta('q'),observed=delta('actual')))
   return stats
  quantiles={}
  for part,mod in [('pooled',None),('rate225',0),('rate400',1)]:
   sub=[v0 for v0 in opps if mod is None or v0['stream']%2==mod]
   quantiles[part]=dict(all=bins(sub,5),bought=bins([x for x in sub if x['paid']],3))
  result[name]=dict(quantiles=quantiles,all=totals(arr),same=totals([s for s in arr if s['same']]),different=totals([s for s in arr if not s['same']]),combo=totals([s for s in arr if s['combo']]),cost=sum(t['cost'] for t in tr),loss=sum(t['loss'] for t in tr),direct=sum(t['direct'] for t in tr),vs_b=ci([t['defer'] for t in tr]),perstream=ci([t['net'] for t in tr]),free_delta=ci([t['direct']-t['loss'] for t in tr]),details=arr,flows=tr)
 return result
def mixcheck(m):
 from audit500 import sha
 a=check('mix.seal');b=read('mix.open');end=check('mix.finish')
 assert a<=b['time']<end and b['seal']==sha('mix.seal')
 plan=raw('mix.plan');data=raw('mix.grade')
 counts=Counter();steps=0
 for r,p,t in zip(m['mix'],plan,data,strict=True):
  assert p['r']==r
  steps+=verify_episode(p['o'],())
  if 'a' in p:steps+=verify_episode(p['v'],p['a'])
  if t is None:
   assert 'q' not in p
   continue
  q=p['q'];arr,num=t;steps+=num
  assert p['o']['bit']==0 and p['v']['bit'] in (1,2) and p['o']['executed']!=p['v']['executed']
  assert q[:2]==[p['a'],()] and len(set(q))==16 and all(q[i+1]==p['a']+q[i] for i in range(2,16,2))
  assert arr.shape==(32,16) and np.isin(arr,[0,1,2,3]).all()
  y=(arr==3);d=y.astype(int)-y[:,:1].astype(int)
  assert np.array_equal(d,(~y[:,:1]&y).astype(int)-(y[:,:1]&~y).astype(int))
  counts[str(p['v']['bit'])]+=1
 return dict(roots=len(plan),by_axis=dict(counts),steps=steps)
def verify(m):
 hashes=chain('T')
 isolate=isolation(raw("T.plan"));tr=traincheck(m);tr["margin"]=marginal(m);tr['mixed']=mixcheck(m)
 check('lockP.json');info,w=fits(m);v=bills(m,w);c=covers(m)
 z=c['local'];u=v['r']['all']
 strong=ci([b['loss']-a['loss'] for a,b in zip(v['r']['flows'],v['s']['flows'],strict=True)])
 a=c['anchored']
 gates=dict(permission=all(not x.get('violations') and not x.get('false_first') and x['unpaid_blocks']>0 and x['scored']>0 for x in isolate),
  strict_tapes=z['tapes'][3]>z['tapes'][2],AO=a['n']>0 and a['pred'][0]>a['pred'][1] and a['AO'][0]>a['AO'][1],
  rollback=a['n']>0 and 362*c['choices'].get('O',0)<=149*a['n'],final_beats_A=a['n']>0 and a['gain']>0,
  strict8=z['roots'][-1]>=8,both_axes=min(c['timely']['n'],c['intact']['n'])>0,groups=z['groups'][1]>z['groups'][0],retained=z['roots'][3]>z['roots'][2],purchases=u['n']>0,strict=c['exact']<.05,net_defer=u['A_vs_B']>0,net_block=u['A_vs_C']>0,full_vs_nopaid=v['r']['loss']<=v['r']['direct'],full_vs_strong=strong['lo']>0)
 return dict(isolation=isolate,strong=strong,hashes=hashes,train=tr,fit=info,bills=v,coverage=c,gates=gates)
