from live472 import *
from concurrent.futures import ProcessPoolExecutor
import time
def wire(r):
 c=ctx(r);v=prefix(c);c2=ctx(r,m=1-c[3]);assert prefix(c2)['spatial']==v['spatial']
 q=inc(c);w=make(c,0);o=w.observe();head=0;stuck=False;z=roll(c,0,q,sp=True)
 for row in z['spatial']:
  b,tags,par=W.N.grid_state(o,head,o.hero,stuck,w.t);a=W.N.grid_edit(q[0],par,b) if tags[0] else b;assert a==row[4];xy=o.hero;o,_=w.step(a);assert list(o.hero)==row[2:4];stuck=o.hero==xy;head=(a+2)%8 if stuck else a%8
 assert w.done
 qs=menu(v,q[0]);a=receipt(z);b=receipt(roll(c,1,q,sp=True));x=[action(v,p) for p in qs];assert np.array_equal(inputs(public(v),x,a,'sealed'),inputs(public(v),x,b,'sealed'))
 bl=run(c,'rfl',blank());logs=bl['log'];assert sum(l['n'] for l in logs)==H and sum(v[0] for v in bl['route_counts'])==sum(l['y'] is not None for l in logs)
 return dict(r=r,matched=True,frames=len(z['spatial']),sealed=True,closed_updates=sum(l['y'] is not None for l in logs))
def gradepair(z):
 r=z['r'];return dict(r=r,confirm=[[[brief(roll(ctx(r,m=m),t,z['q'][i])) for i in z['pair']] for t in range(71,75)] for m in (0,1)])
def gradetrans(z):
 r=z['r'];out=[]
 for j in (0,1):
  c=ctx(r,1,j);rows=[a['br'][j] for a in z['arms']];qs=rows[0]['opts'];assert qs==rows[1]['opts']
  data=[[[brief(roll(c,t,q)) for q in qs] for t in range(lo,lo+4)] for lo in (701,711)]
  out.append(data)
 return dict(r=r,br=out)
def gradestream(z):
 r=z['r'];out=[]
 for j in range(8):
  c=ctx(r,j,int(j>=4));qs=[a[j]['held'] for a in z['arms']]
  d={p:[brief(roll(c,t,p)) for t in range(721,725)] for p in set(map(tuple,qs))}
  out.append([d[tuple(q)] for q in qs])
 return dict(r=r,bl=out)
def pool(fn,data):
 with ProcessPoolExecutor(max_workers=7) as e:return list(e.map(fn,data,chunksize=1))
def record(stage,paths):save(stage+'.json',dict(ns=time.time_ns(),sha={f:sha(f) for f in paths}))
def main():
 w=pool(wire,roots(2410,4));save('wire.json',w)
 p=read('pairs.json');assert all(not z['confirm'] for z in p)
 views=('full','summary','sealed','repeat','wrong');pred=[dict(r=z['r'],key=z['key'],rows=[{a:statement(z,m,a) for a in views} for m in (0,1)]) for z in p];save('predictions.json',pred)
 tr=pool(transfers,roots(2440,96));save('transfer.json',tr)
 sp=pool(stream,roots(2450,64));save('streams.json',sp)
 record('dev_seal',['pairs.json','predictions.json','transfer.json','streams.json','wire.json'])
 for name,fn,data in [('pairgrade',gradepair,p),('transfergrade',gradetrans,tr),('streamgrade',gradestream,sp)]:save(name+'.json',pool(fn,data))
 record('dev_scored',['dev_seal.json','pairgrade.json','transfergrade.json','streamgrade.json'])
if __name__=='__main__':main()

