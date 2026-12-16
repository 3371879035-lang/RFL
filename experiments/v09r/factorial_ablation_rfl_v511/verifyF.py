"""F: hash checks, reconstruction from archived programs/outputs, labels and logs only."""
from audit511 import *
from verifyA import compare,budget,verify_episode,traincheck
from verifyPost import confirm,audit_post
from verifyCross import check_summary
from verifyCV import verify_cv
import os
NAMES=['00','10','11_gen','11_all']
def value(v):
 v=np.array(v,float)
 a=ci(v);a['total']=int(v.sum());a['w_t_l']=[int((v>0).sum()),int((v==0).sum()),int((v<0).sum())]
 a['t']=float(a['mean']*np.sqrt(len(v))/a['sd']) if a['sd'] else float(1e6*np.sign(a['mean']))
 return a
def check_train(m):
 root=Path.cwd()
 check('alternates.lock')
 tr=traincheck(m);cv=verify_cv();sm=check_summary(m)
 post={}
 for k in NAMES:
  folder=(root/k) if k!='11_all' else root
  os.chdir(folder)
  try:
   check('cv.fit');check('post.finish')
   assert read('selection.json')['choice']==cv['selection']['choice']
   assert read('selection.json')['updates_per_fit']==360
   for f in ['fit0.pkl','fit1.pkl','fit2.pkl','support.pkl','mix.plan','mix.grade','cv.plan','cv.grade']:
    assert sha(f)==sha(root/f)
   l=read('training2.json')
   assert [x['arm'] for x in l]==list('srd') and all(x['seed']==501 and x['updates']==1250 and x['params']==240496 for x in l)
   for name in 'rsd':
    w=np.load(name+'.npz');w0=np.load(name+'2.npz')
    assert sum(w[y].size for y in w.files if y not in ('private','temp'))==240496
    assert all(np.array_equal(w[y],w0[y]) for y in w0.files if y!='temp')
    if name!='r':
     base=np.load(root/(name+'.npz'))
     assert all(np.array_equal(w[y],base[y]) for y in w.files)
    if k=='11_gen':
     base=np.load(root/('base_'+name+'2.npz'));gen=np.load('base_'+name+'2.npz')
     assert all(np.array_equal(gen[y],base[y]) for y in gen.files)
   rows=read('cal.json')
   assert len(rows)==128
   for j,n in enumerate('rsd'):
    x,y=np.array([u for l in rows for u in l[j]]).T
    best=min(np.arange(50,201)/100,key=lambda t:np.mean(np.logaddexp(0,x/t)-x*y/t))
    assert abs(np.load(n+'.npz')['temp']-best)<1.e-6
   z=audit_post(m)
   post[k]={x:z[x] for x in ['roots','steps','eligible','folds']}
  finally:os.chdir(root)
 return dict(train=tr,selection=cv,summary=sm,post=post)
def verify(m):
 hashes=chain('F')
 training=check_train(m)
 gen=raw('F.general');c=raw('F.menu');logs=raw('F.flow')
 assert [x['r'] for x in gen]==m['F_general'] and [x['r'] for x in c]==m['F_chain']
 gs={k:[] for k in NAMES}
 for g,y in zip(gen,raw('F.labels'),strict=True):
  b=compare(g,y)['scores'];f=g['f'];t=y[0][:,f,2].astype(float)
  for k,(pre,post) in g['factor'].items():
   p,q=pre[f,2],post[f,2]
   assert np.all((0<=p)&(p<=1)) and np.all((0<=q)&(q<=1))
   top=int(t[:,q.argmax()].sum());before=int(t[:,p.argmax()].sum())
   if k=='11_all':assert top==b['Full']['top'] and before==b['Pre']['top']
   gs[k].append([top,before,b['Summary']['top'],b['StrongFull']['top'],np.mean(center(t-q)**2),np.mean(center(t-p)**2),b['Summary']['relative']])
 post={k:np.load((k+'/' if k in NAMES[:-1] else '')+'post.npz')['r' if k in NAMES else k] for k in NAMES+['d','s']}
 res={k:[] for k in post};loc=0
 for h,y in zip(c,raw('F.bits'),strict=True):
  verify_episode(h['o'],())
  if y is None:
   assert 'q' not in h;continue
  loc+=1;Q=h['q'];assert len(Q)==16 and Q[:2]==[h['a'],()] and len(set(Q))==16
  assert all(Q[i+1]==Q[0]+Q[i] for i in range(2,16,2))
  assert h['o']['bit']==0 and h['v']['bit'] in [1,2] and h['o']['executed']!=h['v']['executed']
  verify_episode(h['v'],Q[0]);bits,steps,w=y
  assert bits.shape==(32,16) and np.isin(bits,[0,1,2,3]).all() and steps>0
  assert np.array_equal(w,(bits[:,1:2]==0)&np.isin(bits[:,:1],[1,2])&np.isin(bits[:,2::2],[1,2])&(bits[:,3::2]==3))
  wins=(bits==3).sum(0)
  for k,a in h['bids'].items():
   j=confirm(a,a['raw'],Q,h['v']['bit'],post[k]);i=a['pick']
   def hit(idx):return int(w[:,idx//2-1].sum()) if idx>=3 and idx%2 else 0
   res[k].append([wins[0],wins[j],wins[i],hit(j),hit(i),int(i>0)])
 flows={}
 for k,rows in logs.items():
  assert [z['r'] for z in rows]==m['F_flow']
  costs=[]
  for z in rows:
   assert z['name']==('s' if k=='s' else 'r') and z['ab']=='full'
   _,v,steps,paid=budget(z);assert not steps and not paid
   costs.append(v)
  flows[k]=np.array(costs)
 chain_stats={};out={};eligible=[];paired={}
 for k in res:
  a,q,d,h,w,l=np.array(res[k]).T
  chain_stats[k]=dict(A=a.sum(),nom=q.sum(),final=d.sum(),nom_strict_roots=(h>0).sum(),strict_roots=(w>0).sum(),strict_tapes=w.sum(),accepted=l.sum(),keep_effect=(d-q).sum())
 s=np.array(res['s']);b=np.array(res['d'])
 for k in NAMES:
  full,pre,sm,ordinary,err,prior,ds=np.array(gs[k]).T
  a,q,d,h,w,l=np.array(res[k]).T
  adv=(flows['s']-flows[k]).sum(1)
  metrics=dict(g_pre=value(full-pre),g_summary=value(full-sm),c_A=value(d-a),c_s=value(d-s[:,2]),c_d=value(d-b[:,2]),stream=value(adv))
  z=[v['t'] for v in metrics.values()]
  ok=all(v['mean']>0 for v in metrics.values()) and all(metrics[k2]['lo']>0 for k2 in ['g_pre','c_A','stream'])
  out[k]=dict(top=[int(xx.sum()) for xx in [full,pre,sm,ordinary]],relative_pre=ci(prior-err),relative_d=ci(ds-err),
   nom_A=value(q-a),nom_s=value(q-s[:,1]),nom_d=value(q-b[:,1]),
   failures=flows[k].sum(),early=flows[k][:,:2].sum(),eligible=ok,metrics=metrics,min_t=min(z),avg_t=np.mean(z))
  if ok:eligible.append(k)
 for i,j in zip(NAMES,NAMES[1:]):
  l,r=np.array(gs[i]),np.array(gs[j]);a,b2=np.array(res[i]),np.array(res[j])
  paired[j+'-'+i]=dict(pre=value(r[:,1]-l[:,1]),general=value(r[:,0]-l[:,0]),nom=value(b2[:,1]-a[:,1]),final=value(b2[:,2]-a[:,2]),failure_saved=value((flows[i]-flows[j]).sum(1)))
 choice=max(eligible,key=lambda k:(out[k]['min_t'],out[k]['avg_t'])) if eligible else None
 return dict(training=training,hashes=hashes,chain=chain_stats,local=loc,configs=out,paired=paired,strong_losses=flows['s'].sum(),choice=choice,gates=dict(eligible=bool(eligible)))
