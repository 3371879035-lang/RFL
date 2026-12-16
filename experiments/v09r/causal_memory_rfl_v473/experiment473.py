from arena473 import *
import json
from concurrent.futures import ProcessPoolExecutor
def save(n,x):
 with (D/n).open('x',encoding='utf8') as f:f.write(N.ar.js(x))
def read(n):return json.loads((D/n).read_bytes())
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
def lock(n,items):save(n,dict(ns=time.time_ns(),files={str(k):sha(k) for k in items}))
def verify(n):
 for k,h in read(n)['files'].items():assert sha(k)==h,k
def pool(fn,args):
 with ProcessPoolExecutor(max_workers=9) as ex:return list(ex.map(fn,args,chunksize=1))
def meta(r):
 a,foot,_,h=run(r,0,0,cap=32,prefix=True);ll=layoutset(r,foot);hashes=[h]+[run(r,0,0,la,cap=32,prefix=True)[3] for la in ll[1:]];assert len(set(hashes))==1
 return ll,dict(prefix=hashes,prefix_steps=a[1],foot=np.flatnonzero(foot).tolist(),objects=[v.tolist() for v in ll])
def wire(r):
 ll,pre=meta(r);z=run(r,11,3,ll[0],record=True);w=init(r,11,ll[0]);seen=pickup=0
 for row in z[2]:
  o=w.observe();assert tuple(row[:2])==o.hero;pts=np.argwhere(o.image[2]);visible=[[o.hero[0]+int(x)-10,o.hero[1]+int(y)-10] for y,x in pts];assert row[5]==visible
  o,f=w.step(row[2]);assert tuple(row[3:5])==o.hero and row[6]==f.buff_pickup and row[7]==round(o.scalar[4]*50);seen+=bool(visible);pickup+=f.buff_pickup
 assert w.done
 fresh=run(r,11,3,ll[0],record=True);assert fresh[0]==z[0] and fresh[2]==z[2]
 return dict(root=r,frames=z[0][1],exposure_frames=seen,pickups=pickup,prefix=pre['prefix'])
def dis(r):
 ll,info=meta(r);receipts=[[run(r,t,3,la,record=True)[2] for t in (11,12)] for la in ll];panels=[[],[],[]];copied=[0,0,0]
 diff=[v[np.any(ll[0]!=v,axis=1)] for v in ll];old=[ll[0][np.any(ll[0]!=v,axis=1)] for v in ll]
 for t in range(100,116):
  rows=[[],[],[]]
  for q in range(5):
   z,foot,_,_=run(r,t,q,ll[0]);rows[0].append(z)
   for j in (1,2):
    cells=np.concatenate([diff[j],old[j]],axis=0)
    if any(foot[y,x] for x,y in cells):v=run(r,t,q,ll[j])[0]
    else:v=z;copied[j]+=1
    rows[j].append(v)
  for j in range(3):panels[j].append(rows[j])
 order=np.random.default_rng(seed(r,'handle')).permutation(5).tolist();scores=np.array(panels)[:,:,:,0].sum(1);noms=[]
 for j in (1,2):
  best=None;support=1
  for ix,a in enumerate(order):
   for b in order[ix+1:]:
    l,h=int(scores[0,a]-scores[0,b]),int(scores[j,a]-scores[j,b]);u=min(abs(l),abs(h))
    if l*h<0 and u>support:best=[a,b,l,h];support=u
  noms.append(best)
 return dict(r=r,**info,receipts=receipts,panel=panels,order=order,noms=noms,reused=copied)
def confirm(z):
 r=z['r'];ll=np.array(z['objects'],dtype=np.int16);result=[]
 for j,pair in enumerate(z['noms'],1):
  if pair is None:result.append(None);continue
  a,b=pair[:2]
  result.append([[[run(r,t,q,ll[s])[0] for q in (a,b)] for t in range(500,532)] for s in (0,j)])
 return dict(r=r,result=result)
def main():
 verify('design_lock.json');save('wire.json',pool(wire,list(range(2510*10**12,2510*10**12+4))))
 z=pool(dis,list(range(2520*10**12,2520*10**12+256)));save('discovery.json',z);lock('discovery_seal.json',['design_lock.json','wire.json','discovery.json']);verify('discovery_seal.json')
 save('confirmation.json',pool(confirm,[dict(r=v['r'],objects=v['objects'],noms=v['noms']) for v in z]));lock('environment_finish.json',['discovery_seal.json','confirmation.json'])
if __name__=='__main__':main()

