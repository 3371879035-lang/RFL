"""Descriptive only after STOP. Fixed search trajectory; same terminal menu; score twice."""
import pilot as V
from pilot import *
def shadow(job):
 g,i=job;r=root(P,g,i);V.gate=rd('regate.json' if g==33 else 'gate.json')
 h=[];ans=[]
 for b,s in enumerate(shifts(r,8,i)):
  c=W.context(r,0,s);rec=[]
  h,f,l=run(c,10000*b,W.incumbent(c),h,b,'learn',record=rec)
  other=rec[-1][-1]
  assert rec[-1][0]=='end'
  ans.append((f,l,other,confirm(c,other,1000000+b*100)))
 return r,ans
if __name__=='__main__':
 check()
 with Pool(11,initializer=V.init) as p:
  for g in [22,33]:batch(p,'term'+str(g),shadow,[(g,i) for i in range(256)])
