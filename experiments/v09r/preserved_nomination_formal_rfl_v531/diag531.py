import ensemble530
from core530 import *
from switch530 import nomination
src=Path('../code2_resolve_formal_rfl_v530/dev')
def measure():
 out=[]
 for h,proof in zip(raw(src/'T.cover'),raw(src/'T.cgrade'),strict=True):
  if not proof:continue
  t=h['terminal'];axis=h['receipt']['bit'];Q=t['menu'];assert len(proof)==32
  s=State(0,[],'r');s.observe((),h['o'],False);s.observe(h['a'],h['receipt'],False)
  m=history(s.M,0);x=s.query(Q,s.left)
  z=dict(r=h['r'],axis=axis,y=np.array([b['menu_bits'] for b in proof]),pred={},choices={},pick={})
  for a,row in [('r',t),('s',t['accessible'])]:
   w=load(a);assert row['menu']==Q
   pub=dict(members=[{k:v for k,v in e.items() if k!='private'} for e in w['members']])
   z['pick'][a]=row['pick']
   for k,net in [(a,w),(a+'0',pub)]:
    p=head(net,m,x);sel=nomination(p,Q,axis)
    if k==a:
     np.testing.assert_allclose(p,row['raw'],rtol=1e-5,atol=1e-5);assert sel['j']==row['j']
    z['pred'][k]=prob(p[:,5:9]);z['choices'][k]=sel['j']
  out.append(z)
 return out
if __name__=='__main__':
 seal('diag.lock',['DIAG.md','diag531.py','before530.json','fixture.json','core530.py','switch530.py','ensemble530.py'])
 dump('diag.pkl',measure())
 seal('diag.finish',['diag.lock','diag.pkl'])
