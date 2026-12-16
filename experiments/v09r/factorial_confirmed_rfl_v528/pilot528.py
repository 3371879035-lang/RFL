from factor528 import *
from end527 import score
from switch527 import decide
def chain(r):
 z=native.schedule(r,'flow',1)[0];scene=task(r,0,11,z)
 o=play(scene);h=dict(r=r,z=z,o=o)
 if o['bit']!=0:return h
 h.update(chains={},pools={},first={})
 for k in 'rsd':
  st=State(0,[],k);st.observe((),o,False)
  Q=[(u,) for u in active(o)]
  h['pools'][k]=Q
  first=h['first'][k]=st.estimate(Q,st.left)[:,11]
  a=Q[int(first.argmax())];v=play(scene,a)
  for b in ('rs' if k!='d' else 'd'):
   s=State(0,[],b);s.observe((),o,False);s.observe(a,v,False)
   menu=s.menu();out=s.estimate(menu,s.left)
   f,pay=s.choose();assert not pay and f in menu and s.left>=5
   local=s.chain_ready()
   sel=decide(b,out,menu,v['bit']) if local else {}
   h['chains'][k+b]=dict(a=a,v=v,menu=menu,out=out,sel=sel,partial=local,final=f)
 return h
def memscore_fast(d):
 cache={}
 def bits(j,w,q,start,n):
  key=j,w,q,start,n
  if key not in cache:cache[key]=[play(task(d['r'],j,t,w),q)['bit'] for t in range(start,start+n)]
  return cache[key]
 old=d['old'];z=d['z'];alt=d['alt']
 a=[np.array([bits(1,w,old,t,n) for w in (z,alt)]) for t,n in [(401,8),(501,12)]]
 def view(k):
  st=np.array([[bits(j+1,z,b['plan'],601,16) for j,b in enumerate(d[l])] for l in [k,'clear']])
  t=np.array([[bits(1,w,q,601,16) for q in (old,b['plan'])] for w,b in ((z,d[k][0]),(alt,d[k+'_fork']))])
  return a,st,t
 return {k:view(k) for k in modes}
if __name__=='__main__':
 for f,h in read('fixture.json').items():assert sha(f)==h
 seal('pilot.lock',sorted(str(x) for x in Path('.').glob('*.py'))+['PILOT.md','pilot_roots.json','before527.json','fixture.json']+list(read('fixture.json')))
 roots=read('pilot_roots.json')
 phases=[('chain',chain,score),('memory',memory,memscore_fast),('stream',series,flowgrade)]
 for k,fn,g in phases:
  print(time.ctime(),k,flush=True)
  dump(k+'.plan',jobs(fn,roots[k]))
 seal('pilot.seal',['pilot.lock']+[k+'.plan' for k,_,_ in phases])
 check('pilot.lock');check('pilot.seal')
 put('pilot.open',dict(time=time.time(),seal=sha('pilot.seal')))
 for k,fn,g in phases:
  dump(k+'.grade',jobs(g,raw(k+'.plan')))
 seal('pilot.finish',['pilot.open']+[k+'.grade' for k,_,_ in phases])
