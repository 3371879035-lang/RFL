"""Reconstruct monetary-equivalent failures, independent-winner fits, seven-slot sets and outcomes. No simulator or learner."""
from audit498 import raw,read,ci,chain,check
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
  pool,w=h['second'];chosen,keys=select7(v,pool,w,table['table'][str(v['bit'])])
  assert chosen==h['coverage'] and len(set(chosen))==7 and all(q[:1]==a for q in pool)
  top=np.argsort(-w,kind='stable')[:7].tolist()
  old,_=select7(v,pool,w,table['baseline'][str(v['bit'])])
  term=h['terminal'];menu=term['menu']
  assert menu==list(dict.fromkeys([a,()]+[q for j in chosen for q in [pool[j][1:],pool[j]]]))
  pred=term['raw'];value=pred[:,9].copy();value[0]=0;value[pred[:,2]<pred[0,2]]=-np.inf
  assert term['ref']==value.argmax()
  pro=1/(1+np.exp(-np.clip(pred[:,2],-30,30)))
  utility=pro-pro[0]
  for i,action in enumerate(menu):
   if len(action)==2:utility[i]*=1/(1+np.exp(-np.clip(pred[i,11],-30,30)))
  assert term['pick']==utility.argmax()
  groups=lambda ids:len(set(keys[i][:2] for i in ids))
  row=dict(root=h['r'],axis=v['bit'],n=len(pool),replica=0,oracle=0,base=0,cover=0,ng0=groups(top),ng1=groups(chosen),ng2=groups(old),legacy=0,ref=0,pick=0,ref_AB=int(len(menu[term['ref']])==2),pick_AB=int(len(menu[term['pick']])==2),wins=[0,0],hit_ids=[])
  for tape,f in enumerate(proof,701):
   row['replica']+=int(0 in f['a']);hit=f['wins'].get(0,[])
   for ei,key in enumerate(('ref','pick')):
    trials=f['decisions'][key];u=menu[term[key]]
    for q,obs in zip(((),a,u[1:],u),trials,strict=True):verify_episode(obs,q)
    yy=[obs['bit'] for obs in trials]
    row['wins'][ei]+=int(yy[3]==3)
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
 return dict(exact=exact,discordant=[plus,minus],order='replica,oracle,independent,complementary,old_coverage,ref,pick',training_axes=ax,entry=dict(origins),first=dict(first),after=dict(end),local=totals(rows),timely=totals([r for r in rows if r['axis']==1]),intact=totals([r for r in rows if r['axis']==2]),groups=contrast([r['ng1']-r['ng0'] for r in rows]),retention=contrast([int(r['cover']>0)-int(r['base']>0) for r in rows]),details=rows)
def verify_w(w,y,coef,n):
 ix=w['k'];assert ix==1+w['scores'][1:].argmax() and w['d']==w['deploy'].argmax()
 assert 28<=w['h']<84 and len(w['x'])==156
 assert w['x'][0]==(w['k']==w['d']) and w['x'][28]==w['scores'][ix]
 pr=np.array([w['scores'][ix],0]) if coef is None else coef[0]+w['x']@coef[1:]
 assert np.allclose(pr,w['values']) and abs(pr[0]-max(pr[1],0)-w['price'])<1e-7
 assert y.shape==(n,3,5) and np.all(y[:,:,3]==0) and np.all(y[:,0,2]==1) and np.all(y[:,2,2]==0)
 assert np.all(y>=0) and np.all(y[:,0,1]<y[:,1,1]) and np.all(y[:,1,1]==y[:,2,1])
 cost=(y[:,:,0]+y[:,:,4]).mean(0)
 return cost[2]-cost[:2]
def fits(m):
 check('value.lock')
 report={};coef=None
 for file,key,target,n in [('offer','value_fit','pilot',2),('pilot','value_cal','final',3)]:
  ds=raw(file+'.pkl');x=[];y=[];fold=[]
  for i,(r,group) in enumerate(zip(m[key],ds,strict=True)):
   assert [a['name'] for a in group]==['r','s']
   for g in group:
    assert g['r']==r;budget(g)
    for _,w,roll in g['records']:
     fold.append(i%4);x.append(w['x']);y.append(verify_w(w,roll,coef,n))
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
   report[key]['adjust']=[]
   for j in range(2):
    f=np.c_[np.ones(len(y)),p[:,j],x[:,0]]
    r=np.diag([0.,1.,20.]);a,b,c=np.linalg.solve(f.T@f+r,f.T@y[:,j]+r[:,1])
    coef[:,j]*=b;coef[0,j]+=a;coef[1,j]+=c;report[key]['adjust'].append([a,b,c])
  assert np.allclose(coef,np.load(target+'.npy'),atol=1e-7)
 return report,coef
def bills(m,coef):
 plan=raw('T.plan');scores=raw('T.grade');result={}
 for idx,name in enumerate(('r','s')):
  arr=[];tr=[]
  for r,group,score in zip(m['value_test'],plan,scores,strict=True):
   g=group[idx];assert g['r']==r and g['name']==name
   _,a,steps,_=budget(g);_,b,free,_=budget(dict(blocks=g['free']));assert free==0
   jset=[j for j,b0 in enumerate(g['blocks']) if any(t[2] for t in b0['log'])]
   assert jset==[it[0][1] for it in g['records']]
   diff=[]
   for (c,attrs,w),roll in zip(g['records'],score[idx],strict=True):
    log=g['blocks'][c[1]]['log'];q=log[len(attrs['log'])]
    assert attrs['log']==log[:len(attrs['log'])] and attrs['right'] and attrs['left']==w['h']
    assert c[0]==r and q[0]==w['Q'][w['k']] and q[2] and w['price']>0
    net=verify_w(w,roll,coef,4);diff.append(net)
    assert len(c)==4 and (c[1]<7 or not roll[:,:,4].any())
    cur=roll[:,:,0].mean(0);next_cost=roll[:,:,4].mean(0)
    arr.append(dict(r=r,j=c[1],same=int(w['k']==w['d']),mean=w['scores'][1:].mean(),quoted=w['values'],actual=net,current=cur,carry=next_cost,combo=len(q[0])==2,late=roll[:,1,2].mean()))
   tr.append(dict(root=r,loss=sum(a),direct=sum(b),cost=steps,n=len(diff),net=sum((x[0] for x in diff)),defer=sum((x[0]-x[1] for x in diff)),actions=dict(Counter(x for b0 in g['blocks'] for x in b0['actions']))))
  def totals(x):
   out=dict(n=len(x),late=sum(v['late'] for v in x))
   for key,k in [('quoted',2),('actual',2),('current',3),('carry',3)]:out[key]=sum((v[key] for v in x),np.zeros(k))
   out['A_vs_B']=out['actual'][0]-out['actual'][1];out['A_vs_C']=out['actual'][0]
   return out
  result[name]=dict(all=totals(arr),same=totals([s for s in arr if s['same']]),different=totals([s for s in arr if not s['same']]),combo=totals([s for s in arr if s['combo']]),cost=sum(t['cost'] for t in tr),loss=sum(t['loss'] for t in tr),direct=sum(t['direct'] for t in tr),vs_b=ci([t['defer'] for t in tr]),perstream=ci([t['net'] for t in tr]),free_delta=ci([t['direct']-t['loss'] for t in tr]),details=arr,flows=tr)
 return result
def verify(m):
 hashes=chain('T')
 tr=traincheck(m)
 check('lockP.json');info,w=fits(m);v=bills(m,w);c=covers(m)
 z=c['local'];u=v['r']['all']
 strong=ci([b['loss']-a['loss'] for a,b in zip(v['r']['flows'],v['s']['flows'],strict=True)])
 gates=dict(both_axes=min(c['timely']['n'],c['intact']['n'])>0,groups=z['groups'][1]>z['groups'][0],retained=z['roots'][3]>z['roots'][2],purchases=u['n']>0,strict=c['exact']<.05,net_defer=u['A_vs_B']>0,net_block=u['A_vs_C']>0,full_vs_nopaid=v['r']['loss']<=v['r']['direct'],full_vs_strong=strong['lo']>0)
 return dict(strong=strong,hashes=hashes,train=tr,fit=info,bills=v,coverage=c,gates=gates)
