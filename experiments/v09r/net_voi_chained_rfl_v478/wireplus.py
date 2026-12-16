from features478 import *
def check(r):
 c=context(r);q=incumbent(c);v=roll(c,0,q,receipt=True);d=candidates(v,q)
 tests=0
 for a in sorted(d,key=lambda u:u[6]<28):
  z=roll(c,0,a,receipt=True);tests+=1
  def diff(a,b):return next(((k,x) for k,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),(-1,-1))
  assert diff(z,v)==d[a]
  for ab,di in candidates(z,a).items():
   if ab[9]<40:continue
   b=setedit(q,ab[7:]);u=roll(c,0,b);w=roll(c,0,ab,receipt=True);tests+=1
   assert diff(w,z)==di and divergence(z,[ab])[0]==di
   if diff(w,u)[0]<0:continue
   ref=reference(c,0,ab,detail=True,receipt=True)
   assert trim(w)==trim(ref) and w['actions']==ref['actions']
   for i,row in enumerate(ref['spatial']):
    assert row[:26]==w['spatial'][i,:26].tolist()
   return dict(r=r,ab=ab,frames=w['n'],tests=tests,vs_a=di,vs_b=diff(w,u),vs_o=diff(z,v))
 raise ValueError(r)
if __name__=='__main__':
 data=pool(check,roots('wire'),8);print(data);put('dual.json',data)
