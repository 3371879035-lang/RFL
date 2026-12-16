"""Descriptive replay of chosen prices only; no environment calls or future reads."""
from core496 import *
def one(group):
 M=[];rows=[]
 for j,b in enumerate(group[0]['blocks']):
  s=State(j,M,'r')
  for i,(q,v,paid) in enumerate(b['log']):
   if s.log and s.right and s.left>=28 and len(s.menu())>1:
    Q=s.menu();w=s.estimate(Q,s.left)
    d=w[:,9].copy();d[w[:,2]<w[0,2]]=-np.inf;d[0]=0
    k=1+int(w[1:,10].argmax())
    price=w[k,10]
    assert paid==(price>0)
    direct=int(d.argmax())
    assert q==Q[k if paid else direct]
    rows.append([j,i,len(Q)-1,float(w[1:,10].mean()),float(price),int(paid),int(direct==k),int(len(Q[k])==2),int(direct==0)])
   if paid:s.right=False
   s.observe(q,v,paid)
  M=s.M
 return rows
if __name__=='__main__':
 tag=sys.argv[1];assert tag in ('B','stream')
 name='B' if tag=='B' else 'C'
 check(name+'.finish');check(name+'.seal')
 d=np.array([e for row in jobs(one,raw(tag+'.plan')) for e in row])
 y=d[d[:,5]==1]
 print(tag,len(d),d[:,2:5].mean(0),len(y),y[:,2:].mean(0),flush=True)
 put(tag+'.prices.json',dict(columns='block0,prior,options,pool_mean,max,paid,also_best,combo,stay',rows=d))
