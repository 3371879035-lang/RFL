"""All three releases are paired by root. No T roots or feedback used."""
from mix506 import *
def plan(r):
 z=native.schedule(r,'flow',1)[0];c=task(r,0,11,z);o=play(c)
 d=dict(r=r,o=o,menus=[])
 if o['bit']:return d
 opts=[(a,) for a in active(o)]
 d['opts']=opts
 for a_model,b_model in [('control_r2','control_r2'),('control_r2','base_r2'),('base_r2','base_r2')]:
  l=State(0,[],a_model);l.observe((),o,False)
  first=l.estimate(opts,l.left)[:,11];a=opts[first.argmax()]
  v=play(c,a)
  g=dict(r=r,a=a,v=v,first=first)
  if v['bit'] in (1,2) and v['executed']!=o['executed']:
   s=State(0,[],b_model);s.observe((),o,False);s.observe(a,v,False)
   pool=[a+(b,) for b in active(v)]
   w=s.estimate(pool,s.left)[:,11];ix=retrieve(s,pool)
   q=menu(s,pool,ix)
   g.update(q=q,m=history(s.M,0),x=s.query(q,s.left),pool=pool,score=w,ix=ix)
  d['menus'].append(g)
 return d
def grade(d):
 return [measure(g) for g in d['menus']]
if __name__=='__main__':
 check('cv.lock')
 plans=jobs(plan,read('roots.json')['marginal'])
 dump('cv.plan',plans)
 seal('cv.seal',['cv.plan','cv.lock'])
 put('cv.open',dict(time=time.time(),seal=sha('cv.seal')))
 dump('cv.grade',jobs(grade,plans))
 seal('cv.finish',['cv.open','cv.grade'])
