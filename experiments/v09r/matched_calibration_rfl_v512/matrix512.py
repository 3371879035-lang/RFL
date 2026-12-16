"""Training-only matched calibration. No development/future labels enter proposal or fit."""
from post512 import *
import mix512

def proposal(w,m,x,Q,v,summary=False):
 out=head(w,m,x,summary)
 return dict(q=Q,out=out,**nomination(out,Q,v['bit']))

def early(r):
 g=mix512.build(r)
 if 'q' not in g:return g
 m,x,Q=g.pop('m'),g.pop('x'),g.pop('q')
 arms=g['arms']={}
 for name in ['r','s']:
  for summ in [False,True]:
   arms[name+('_summary' if summ else '')]=proposal(load(name+'2'),m,x,Q,g['v'],summ)
 arms['d']=proposal(load('d2'),*brief(m,x),Q,g['v'])
 return g

@functools.lru_cache(None)
def coefficients(prefix):return dict(np.load(prefix+'post.npz'))

def plans(r):
 a,b=early(r),capture(r)
 assert a['o']==b['o']
 if 'arms' in b:
  st=State(0,[],'s2')
  st.observe((),b['o'],False);st.observe(b['a'],b['v'],False)
  Q=b['arms']['r']['q']
  b['arms']['same']=proposal(load('s2'),history(st.M,0),st.query(Q,st.left),Q,b['v'])
 for g in (a,b):
  for k,cand in g.get('arms',{}).items():
   k2='s' if k=='same' else k
   cand['quote']={'raw':cand['raw_gain']}
   for source,prefix in [('early','early.'),('late','')]:
    cand['quote'][source]=float((np.r_[1.,cand['features']]@coefficients(prefix)[k2].T).mean())
 return (a,b)
def grade(v):return tuple(actual(g) for g in v)

def lock_method(test,labels):
 co=coefficients('').copy()
 table={}
 for key in 'rsd':
  gain=old=kept=n=0
  for (_,g),(_,t) in zip(test,labels,strict=True):
   if t is None:continue
   q,y,_=t;a=g['arms'][key]
   net=int((y[:,q.index(a['q'][a['j']])]==3).sum()-(y[:,0]==3).sum())
   if a['quote']['late']>0:gain+=net
   else:kept+=net;n+=1
   if a['raw_gain']>0:old+=net
  use=n>0 and kept<0 and gain>=old
  if not use:
   co[key]=np.zeros_like(co[key]);co[key][:,1]=1;co[key][:,2]=-1
  table[key]=dict(method='late' if use else 'raw',reject_n=n,reject_net=kept,calibrated=gain,raw=old)
 Path('active').mkdir()
 np.savez('active/post.npz',**co)
 put('active/method.json',table)
 print('training only',table,flush=True)

if __name__=='__main__':
 check('lockX.json')
 m=read('roots.json')
 p=jobs(early,m['post']);dump('early.post.plan',p)
 seal('early.seal',['lockX.json','early.post.plan'])
 put('early.open',dict(time=time.time(),seal=sha('early.seal')))
 y=jobs(actual,p);dump('early.post.grade',y)
 train(p,y,'early.')
 seal('early.finish',['early.open','early.post.grade','early.oof.pkl','early.post.npz'])
 c=jobs(plans,m['cross']);dump('X.plan',c)
 seal('X.seal',['lockX.json','early.seal','early.finish','X.plan','post.npz'])
 put('X.open',dict(time=time.time(),seal=sha('X.seal')))
 y=jobs(grade,c);dump('X.grade',y)
 lock_method(c,y)
 seal('X.finish',['X.open','X.grade','active/post.npz','active/method.json'])
