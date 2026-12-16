"""Reconstruct monetary-equivalent failures, independent-winner fits, seven-slot sets and outcomes. No simulator or learner."""
from audit497 import raw,read,ci,chain,check
from verifyA import budget,verify_episode,traincheck
from verifyP import replay
from collections import Counter
import numpy as np

def sig(v,b):
 r,j,lo,hi,d=b
 ix=tuple(t for t,(x,a,u) in enumerate(zip(v['state'],v['request'],v['submitted'])) if r==a and d!=u and lo<=(*x,t)[j]<=hi)
 return ix[0],d,j,ix
def select7(v,pool,score,table):
 keys=[sig(v,q[1]) for q in pool]
 base=np.exp(-np.logaddexp(0.,-score.astype(float)));chosen=[]
 for _ in range(7):
  j=int(base.argmax());chosen.append(j)
  t,y,l,I=keys[j]
  for i,(u,b,k,J) in enumerate(keys):
   code=4 if b==y and J==I else 3 if b==y and u==t else 2 if u==t else 1 if b==y else 0
   base[i]*=1-table[code*2+int(k==l)]
  base[chosen]=-1
 return chosen,keys
def contrast(vals):
 return ci(vals) if len(vals)>1 else dict(n=len(vals),mean=np.mean(vals) if len(vals) else None)
def covers(m):
 data=raw('axes.pkl');assert [x[0] for x in data]==m['ceiling']+read('extra.json')
 cnt=np.zeros((3,10,2),int);ax=np.zeros((2,3),int)
 for _,stats,items in data:
  for k,n in stats:cnt[k]+=n
  for i,n,h in items:ax[i-1]+=[int(n>0),n,h]
 table=read('coverage.json')
 assert np.array_equal(cnt,table['counts'])
 for z in (1,2):assert np.allclose(table['table'][str(z)],(cnt[z,:,1]+.5)/(1+cnt[z].sum(1)))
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
  groups=lambda ids:len(set(keys[i][:2] for i in ids))
  row=dict(root=h['r'],axis=v['bit'],n=len(pool),replica=0,oracle=0,base=0,cover=0,ng0=groups(top),ng1=groups(chosen))
  for f in proof:
   row['replica']+=int(0 in f['a']);hit=f['wins'].get(0,[])
   if not hit:continue
   assert 0 in f['a'] and f['possible'] and f['o'][0]==0
   i,j,vs=f['examples'];assert i==0 and j in hit
   for v0,u in zip(vs,[(),a,pool[j][1:],pool[j]]):replay(v0,u)
   assert vs[0]['bit']==0 and vs[1]['bit'] in (1,2) and vs[2]['bit']!=3 and vs[3]['bit']==3
   for i,j in ((0,1),(0,2),(1,3),(2,3)):assert any(a!=b for a,b in zip(vs[i]['executed'],vs[j]['executed']))
   row['oracle']+=1
   row['base']+=int(not set(top).isdisjoint(hit));row['cover']+=int(not set(chosen).isdisjoint(hit))
  rows.append(row)
 def totals(z):
  return dict(n=len(z),groups=[sum(r[k] for r in z) for k in ('ng0','ng1')],tapes=[sum(r[k] for r in z) for k in ('replica','oracle','base','cover')],roots=[sum(r[k]>0 for r in z) for k in ('replica','oracle','base','cover')])
 return dict(training_axes=ax,entry=dict(origins),first=dict(first),after=dict(end),local=totals(rows),timely=totals([r for r in rows if r['axis']==1]),intact=totals([r for r in rows if r['axis']==2]),groups=contrast([r['ng1']-r['ng0'] for r in rows]),retention=contrast([int(r['cover']>0)-int(r['base']>0) for r in rows]),details=rows)
def verify_w(w,y,coef,n):
 ix=w['k'];assert ix==1+w['scores'][1:].argmax() and w['d']==w['deploy'].argmax()
 assert 28<=w['h']<84 and len(w['x'])==156
 assert w['x'][0]==(w['k']==w['d']) and w['x'][28]==w['scores'][ix]
 pr=w['scores'][ix] if coef is None else coef[0]+w['x']@coef[1:]
 assert abs(pr-w['price'])<1e-7
 assert y.shape==(n,2,4) and np.all(y[:,:,3]==0) and np.all(y[:,1,2]==1)
 assert np.all(y[:,:,0]>=0) and np.all(y[:,0,1]>y[:,1,1]) and np.all(y[:,1,1]>=0)
 return float(np.mean(y[:,0,0]-y[:,1,0]))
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
  x=np.stack(x);y=np.array(y);fold=np.array(fold);report[key]=dict(n=len(y),mean=y.mean())
  if coef is None:
   def fit(ix,reg):
    mu=x[ix].mean(0);sc=x[ix].std(0).clip(.02);z=(x[ix]-mu)/sc
    v=np.linalg.solve(z.T@z+reg*np.eye(z.shape[1]),z.T@y[ix])/sc
    return np.r_[y[ix].mean()-mu@v,v]
   mse={}
   for lam in (10,100,1000,10000):
    pred=np.zeros_like(y)
    for f in range(4):
     w=fit(fold!=f,lam);pred[fold==f]=w[0]+x[fold==f]@w[1:]
    mse[lam]=np.mean((pred-y)**2)
   coef=fit(fold>=0,min(mse,key=mse.get));report[key]['oof']=mse
  else:
   p=x@coef[1:]+coef[0]
   f=np.c_[np.ones(len(y)),p,x[:,0]]
   r=np.diag([0.,1.,20.]);a,b,c=np.linalg.solve(f.T@f+r,f.T@y+r[:,1])
   coef=coef*b;coef[0]+=a;coef[1]+=c;report[key]['adjust']=[a,b,c]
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
    arr.append(dict(r=r,j=c[1],same=int(w['k']==w['d']),mean=w['scores'][1:].mean(),quoted=w['price'],actual=net,combo=len(q[0])==2,late=roll[:,0,2].mean()))
   tr.append(dict(root=r,loss=sum(a),direct=sum(b),cost=steps,n=len(diff),net=sum(diff)))
  def totals(x):
   return dict(n=len(x),pred=sum(v['quoted'] for v in x),net=sum(v['actual'] for v in x),late=sum(v['late'] for v in x),positive=sum(v['actual']>0 for v in x),negative=sum(v['actual']<0 for v in x))
  result[name]=dict(all=totals(arr),same=totals([s for s in arr if s['same']]),different=totals([s for s in arr if not s['same']]),combo=totals([s for s in arr if s['combo']]),cost=sum(t['cost'] for t in tr),loss=sum(t['loss'] for t in tr),direct=sum(t['direct'] for t in tr),perstream=ci([t['net'] for t in tr]),free_delta=ci([t['direct']-t['loss'] for t in tr]),details=arr,flows=tr)
 return result
def verify(m):
 hashes=chain('T')
 tr=traincheck(m)
 check('lockP.json');info,w=fits(m);v=bills(m,w);c=covers(m)
 z=c['local'];u=v['r']['all']
 gates=dict(both_axes=min(c['timely']['n'],c['intact']['n'])>0,groups=z['groups'][1]>z['groups'][0],retained=z['roots'][3]>z['roots'][2],purchases=u['n']>0,net=u['net']>0)
 return dict(hashes=hashes,train=tr,fit=info,bills=v,coverage=c,gates=gates)
