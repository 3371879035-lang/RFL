"""Root-level matched training-fold check, no learner/environment imports."""
from audit509 import *
from verifyA import verify_episode
from verifyT import select7
def verify_cv():
 hashes=chain('cv');assert check('cv.fit')>check('cv.finish')
 m=read('roots.json');p=raw('cv.plan');g=raw('cv.grade');pred=raw('cv.pred')
 result=read('selection.json');counts=np.zeros((3,8),int)
 tab=read('coverage.json')['table']
 vec={k:np.zeros((3,2),int) for k in pred}
 assert set(vec)=={'sA','sB','rA','rB','dA','dB'}
 order=[];fail=0;fold=np.zeros((3,4),int)
 steps=0
 for r,h,sc in zip(m['marginal'],p,g,strict=True):
  assert r==h['r']
  steps+=verify_episode(h['o'],())
  if h['o']['bit']!=0:
   assert not h['menus'] and not sc;continue
  fail+=1
  assert len(h['menus'])==3 and h['menus'][0]['a']==h['menus'][1]['a']
  for l,(a,b) in enumerate(zip(h['menus'],sc,strict=True)):
   assert a['r']==r and a['a']==h['opts'][a['first'].argmax()]
   steps+=verify_episode(a['v'],a['a'])
   counts[l,0]+=int(any(q[0][:2]==(3,0) and q[0][-1]==2 for q in h['opts']))
   counts[l,1]+=int(a['a'][0][:2]==(3,0) and a['a'][0][-1]==2)
   counts[l,2]+=int(a['v']['bit']==3)
   if b is None:
    assert a['v']['bit'] not in (1,2) or a['v']['executed']==h['o']['executed'];continue
   counts[l,3]+=1;counts[l,4]+=int(a['v']['bit']==1)
   ix=select7(a['v'],a['pool'],a['score'],tab[str(a['v']['bit'])])[0]
   assert a['ix']==ix and len(set(ix))==7
   assert a['q']==[a['a'],()]+[u for j in ix for u in (a['pool'][j][1:],a['pool'][j])]
   f,n,hit=b;steps+=n
   assert np.array_equal(hit,(f[:,1:2]==0)&np.isin(f[:,:1],[1,2])&np.isin(f[:,2::2],[1,2])&(f[:,3::2]==3))
   counts[l,5:]+=[int(hit.any()),hit.any(1).sum(),hit.any(0).sum()]
   fold[l,r%4]+=1
   for k,v in pred.items():
    y=v[len(order)];assert (y>=0).all() and (y<=1).all()
    j=1+int(np.argmax(y[1:,0]-y[1:,1]))
    vec[k][l]+= [int((f[:,j]==3).sum())-int((f[:,0]==3).sum()),int(j>=3 and j%2 and hit[:,j//2-1].any())]
   order.append(r)
 for k,val in vec.items():assert len(pred[k])==len(order) and val.tolist()==result['score'][k]
 best=max('AB',key=lambda k:tuple((vec['r'+k]+vec['s'+k])[0]))
 assert best==result['choice']
 for arm in 'rsd':
  x=np.load('base_'+arm+'2.npz');y=np.load(arm+'2.npz')
  for k in x.files:
   i,j=x[k],y[k]
   if k in ('mix.2.weight','mix.2.bias'):i,j=i[:128],j[:128]
   if k=='mix.4.weight':i,j=i[:,:128],j[:,:128]
   assert np.array_equal(i,j),k
  assert y['private']==1
 assert [u['updates'] for u in read('control_training2.json')]==[1250,1250]
 return dict(hashes=hashes,training=len(p),failed=fail,columns='heat_available,heat_chosen,direct,local,timely,covered_roots,tapes,slots',levels='coupled,coupledA_free7,freeA_free7',counts=counts,folds=fold,selection=result,steps=steps)
if __name__=='__main__':
 z=verify_cv();save('cv.audit',z);print(z)
