"""No environment or network imports: verify the matched factor experiment and freeze decisions."""
from audit512 import *
from verifyPost import winner,audit_post
from verifyA import verify_episode
from verifyCV import verify_cv

def contrast(v):
 x=np.asarray(v,dtype=float)
 return dict(net=int(x.sum()),ci=ci(x/32) if len(x)>1 else None)
def report(rows,source):
 a,q,r,b,x=map(np.array,zip(*[(v['a'],v['q'],v['rescue'],v['harm'],v[source]) for v in rows]))
 chosen=x>0;net=q-a
 assert np.array_equal(net,r-b)
 def stats(idx):
  return dict(n=int(idx.sum()),pred=32*x[idx].sum(),rescue=r[idx].sum(),harm=b[idx].sum(),**contrast(net[idx]))
 raw=np.array([v['raw']>0 for v in rows])
 wins=np.where(chosen,q,a)
 return dict(n=len(a),A=a.sum(),nominated=q.sum(),wins=wins.sum(),gain=contrast(wins-a),
  vs_raw=contrast(wins-np.where(raw,q,a)),accepted=stats(chosen),rejected=stats(~chosen),
  mse=float(np.mean((x-net/32)**2)))
def verify(m):
 hashes=chain('X')
 check('early.seal');check('early.finish')
 e=read('early.open')
 assert check('lockX.json')<check('early.seal')<=e['time']<check('early.finish')<check('X.seal')
 assert e['seal']==sha('early.seal')
 assert set(m['cross']).isdisjoint(m['post']) and len(m['cross'])==4096
 cv=verify_cv()
 assert cv['selection']['choice']=='A'
 fit={name:audit_post(m,p) for name,p in [('early','early.'),('late','')]}
 pa=raw('early.post.plan');pb=raw('post.plan')
 assert all(u['o']==v['o'] for u,v in zip(pa,pb,strict=True))
 co={'early':np.load('early.post.npz'),'late':np.load('post.npz')}
 p=raw('X.plan');lab=raw('X.grade')
 records={j:{} for j in ('early','late')}
 costs=[0,0]
 for root,h,t in zip(m['cross'],p,lab,strict=True):
  assert h[0]['o']==h[1]['o']
  for j,name in enumerate(records):
   g=h[j];l=t[j];assert g['r']==root
   costs[j]+=verify_episode(g['o'],())
   if 'a' in g:costs[j]+=verify_episode(g['v'],g['a'])
   if l is None:
    assert 'arms' not in g and ('a' not in g or g['v']['bit'] not in (1,2) or g['v']['executed']==g['o']['executed'])
    continue
   assert g['o']['bit']==0 and g['v']['bit'] in (1,2) and g['v']['executed']!=g['o']['executed']
   assert g['arms']['d']['q']==g['arms']['r']['q']==g['arms']['s' if not j else 'same']['q']
   Q,y,n=l;costs[j]+=n
   assert y.shape==(32,len(Q)) and np.isin(y,[0,1,2,3]).all() and Q[0]==g['a']
   record=records[name][root]={}
   for key,c in g['arms'].items():
    menu=c['q'];ax=g['v']['bit']
    assert menu[:2]==[g['a'],()] and len(set(menu))==16 and all(menu[i+1]==menu[0]+menu[i] for i in range(2,16,2))
    ix,features=winner(c['out'],menu,ax)
    assert ix==c['j'] and np.allclose(features,c['features'])
    A=y[:,0]==3;q=y[:,Q.index(menu[ix])]==3
    data=dict(a=int(A.sum()),q=int(q.sum()),rescue=int((~A&q).sum()),harm=int((A&~q).sum()))
    data['raw']=float(features[0]-features[1])
    for source in co:
     w=co[source]['s' if key=='same' else key]
     data[source]=float(np.mean(w[:,0]+w[:,1:]@features))
    for label in ['raw','early','late']:
     assert abs(data[label]-c['quote'][label])<1e-8 and (data[label]>0)==(c['quote'][label]>0)
    record[key]=data
 matrix={};inter=set(records['early'])&set(records['late'])
 def policy(v,arm,src):
  e=v[arm]
  return e['q'] if e[src]>0 else e['a']
 for col,R in records.items():
  tab=matrix[col]={}
  for arm in next(iter(R.values())):
   rows=[v[arm] for v in R.values()]
   tab[arm]={}
   for src in ['raw','early','late']:
    z=report(rows,src)
    for other in ('d','s'):
     z['over_'+other]=contrast([policy(v,arm,src)-policy(v,other,src) for v in R.values()])
    tab[arm][src]=z
   tab[arm]['same_minus_cross']=contrast([policy(v,arm,col)-policy(v,arm,'early' if col=='late' else 'late') for v in R.values()])
 methods=read('active/method.json');deployed=np.load('active/post.npz')
 for key in 'rsd':
  a=matrix['late'][key];l=a['late'];r=l['rejected']
  use=r['n']>0 and r['net']<0 and l['wins']>=a['raw']['wins']
  assert methods[key]==dict(method='late' if use else 'raw',reject_n=r['n'],reject_net=r['net'],calibrated=l['gain']['net'],raw=a['raw']['gain']['net'])
  w=co['late'][key].copy()
  if not use:w[:]=0;w[:,1]=1;w[:,2]=-1
  assert np.array_equal(w,deployed[key])
 choices={k:methods[k]['method'] for k in methods}
 outcomes={k:np.array([policy(v,k,src) for v in records['late'].values()]) for k,src in choices.items()}
 paired={}
 for arm in 'rsd':
  def mx(col,src):return np.array([policy(records[col][i],arm,src) for i in sorted(inter)])
  a=mx('early','early')-mx('early','late')
  b=mx('late','late')-mx('late','early')
  paired[arm]=dict(n=len(inter),early=contrast(a),late=contrast(b),interaction=contrast(a+b))
 return dict(hashes=hashes,fit=fit,holdout=len(p),paired=paired,matrix=matrix,methods=methods,
   selected={k:int(v.sum()) for k,v in outcomes.items()},costs=costs,
   gates={'fit_and_choice_verified':True})
