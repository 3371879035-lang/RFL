from factor529 import *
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
 seal('pilot.lock',sorted(str(x) for x in Path('.').glob('*.py'))+['../PILOT.md','pilot_roots.json','../before528.json','fixture.json']+list(read('fixture.json')))
 roots=read('pilot_roots.json')
 phases=[('memory',memory,memscore_fast),('stream',series,flowgrade)]
 for k,fn,g in phases:
  print(time.ctime(),k,flush=True)
  dump(k+'.plan',jobs(fn,roots[k]))
 seal('pilot.seal',['pilot.lock']+[k+'.plan' for k,_,_ in phases])
 check('pilot.lock');check('pilot.seal')
 put('pilot.open',dict(time=time.time(),seal=sha('pilot.seal')))
 for k,fn,g in phases:
  dump(k+'.grade',jobs(g,raw(k+'.plan')))
 seal('pilot.finish',['pilot.open']+[k+'.grade' for k,_,_ in phases])
