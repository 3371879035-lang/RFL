"""No simulator, no learner: recompute eligible history, sample membership, coverage & tape labels."""
from audit534 import *
from verifyA import verify_episode
from verifyT import select7
def actions(o,q):
 a,j,low,hi,b=q[0]
 return tuple(b if r==a and low<=(*s,i)[j]<=hi else r for i,(r,s) in enumerate(zip(o['request'],o['state'])))
def check_source(tag,plans,roots):
 history=raw(tag+'.history');tab=read('coverage.json')['table']
 expanded=tag!='cv' and not Path('replica.json').exists()
 count=3 if tag=='cv' else 1
 status={k:dict(entry=0,attempts=0,initial_steps=0,first_steps=0,eligible=[0]*count,multi_available=0,retained=[0]*count,multi_used=0,axis=([0]*4 if expanded else [0,0]),folds=[0]*4) for k in 'rsd'}
 ids={a:{} for a in status}
 for i,(r,g) in enumerate(zip(roots,history,strict=True)):
  assert r==g['r']
  o=g['o'];n=verify_episode(o,())
  for a in status:status[a]['initial_steps']+=n
  if o['bit']!=0:assert 'arms' not in g;continue
  for arm,z in status.items():
   z['entry']+=1
   src=g['arms'][arm];opts=g['opts']
   assert len(opts)==len(src['score']) and len(src['ids'])==len(src['receipts'])==count
   order=np.argsort(-src['score'],kind='stable').tolist()
   keep=[];seen=set()
   for j in order:
    q=actions(o,opts[j])
    if q not in seen:keep.append(j);seen.add(q)
    if len(keep)==count:break
   assert src['ids']==(keep+[j for j in order if j not in keep])[:count]
   ok=0
   for l,(idx,v) in enumerate(zip(src['ids'],src['receipts'])):
    z['first_steps']+=verify_episode(v,opts[idx]);z['attempts']+=1
    if expanded or v['bit'] in (1,2) and v['executed']!=o['executed']:
     z['eligible'][l]+=1;ok+=1
     key=(r%4)+4*((1,0,0,2)[v['bit']] if expanded else int(l>0))
     h=hashlib.sha256(('%s:%d:%d'%(tag,r,l)).encode()).digest()
     ids[arm].setdefault(key,[]).append((h,i,l))
   z['multi_available']+=int(ok>=2)
 expected=[]
 for b in range(12 if expanded else 8 if count==3 else 4):
  take=min(len(x.get(b,[])) for x in ids.values())
  for arm in 'rsd':
   expected.extend((arm,i,l) for _,i,l in sorted(ids[arm].get(b,[]))[:take])
 used={k:{} for k in status}
 for (a,i,l),v in zip(expected,plans,strict=True):
  g=history[i];r=g['r'];d=g['arms'][a]
  assert (r,a,l)==(v['r'],v['arm'],v['l'])
  assert g['opts'][d['ids'][l]]==v['a'] and d['receipts'][l]==v['v']
  bit=v['v']['bit']
  if expanded:
   stem=a+('_none','','','_all')[bit]
   assert set(v['arms'])==({a,a+'_summary'} if bit in (1,2) and a!='d' else {stem})
  if bit in (1,2):t=tab[str(bit)]
  else:
   u=read('coverage.json')['baseline'];t=np.mean([u['1'],u['2']],0)
  ix=select7(v['v'],v['pool'],v['score'],t)[0]
  assert ix==v['ix'] and len(set(ix))==7
  assert v['q']==[v['a'],()]+[u for j in ix for u in (v['pool'][j][1:],v['pool'][j])]
  assert len(set(v['q']))==16 and all(q[:1]==v['a'] for q in v['pool'])
  if a=='d':assert not v['x'][:,83:].any() and not v['m'][:,42:234].any()
  for j,o in enumerate([g['o'],v['v']]):
   assert np.allclose(v['m'][j,38:42],[o['bit']&1,o['bit']>>1,len(o['hits'])/14,len(o['state'])/14])
  z=status[a];z['retained'][l]+=1;z['folds'][r%4]+=1;z['axis'][bit if expanded else bit-1]+=1
  used[a][r]=used[a].get(r,0)+1
 for k in status:
  status[k]['multi_used']=sum(n>1 for n in used[k].values());status[k]['unique_roots']=len(used[k])
 assert len(set(tuple(z['folds']) for z in status.values()))==1
 return status
def verify_cv():
 hashes=chain('cv');assert check('cv.fit')>check('cv.finish')
 assert all(a['align'] for a in read('training2.json'))
 plans=raw('cv.plan');grades=raw('cv.grade')
 status=check_source('cv',plans,read('roots.json')['marginal'])
 for s in status.values():s.update(strict=0,menus=0,steps=0)
 for p,(y,n,h) in zip(plans,grades,strict=True):
  assert y.shape==(32,16) and y.min()>=0 and y.max()<=3
  assert np.array_equal(h,(y[:,1:2]==0)&np.isin(y[:,:1],[1,2])&np.isin(y[:,2::2],[1,2])&(y[:,3::2]==3))
  z=status[p['arm']];z['steps']+=n;z['strict']+=int(h.any());z['menus']+=1
 sel=read('selection.json');assert sel['choice']=='A' and sel['updates_per_fit']==360
 for arm,z in status.items():
  assert sel['counts'][arm]==[z['retained'][0],sum(z['retained'][1:])]
  assert z['multi_used']>0 and sel['gap'][arm]<2e-5
  x=np.load('base_'+arm+'2.npz');y=np.load(arm+'2.npz')
  for key in x.files:
   p,q=x[key],y[key]
   if key in ('mix.2.weight','mix.2.bias'):p,q=p[:128],q[:128]
   if key=='mix.4.weight':p,q=p[:,:128],q[:,:128]
   assert np.array_equal(p,q),key
  assert y['private']==1
 return dict(hashes=hashes,arms=status,selection=sel)
if __name__=='__main__':
 z=verify_cv();save('cv.audit',z);print(z)
