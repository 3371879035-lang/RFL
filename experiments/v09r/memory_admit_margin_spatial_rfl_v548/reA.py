import pilot as V
from pilot import *
def onpolicy(i):
 r=root(P,14,i,True);assert r%2==1
 c,M,q=warm(r);reset=i%2;shift=i//2%2
 c1=W.context(r,0,shift)
 ks=[];one=(M+[packet(q,play(c1,10000,q),1)])[-L:]
 act(one,1,0,'one','learn',ks)
 H=run(c1,10000,W.incumbent(c1) if reset else q,M,1,'learn')[0]
 c2=W.context(r,0,shift+(i//4%2 if reset else 0))
 end,fin,log=run(c2,20000,W.incumbent(c2) if reset else q,H,2,'learn',collect=ks)
 ans=[];checks=[]
 for task,h,n,C,D,x in ks:
  b=h[-1][2];loc=[t for t in h if t[2]==b]
  a,d=[plain(T.w,'r',loc,Q,b,task!='go') for Q in (C,D)]
  assert C[:7]==D[:-1] and len(D)<=K
  def outcome(q):
   if task!='go':return [0,sum(confirm(c1 if task=='one' else c2,q,31000 if task=='one' else 32000))]
   _,f,l=run(c2,20000+len(loc),q,h,b,'learn',n)
   return [2*cap(l),sum(confirm(c2,f,50000,8))]
  y=[outcome(q) for q in (a,d)] if a!=d else [[0,0],[0,0]]
  if task=='go' and a!=d:
   use=int(x@V.gate['go']['w']>0)
   real=cap(log[len(loc):])
   assert y[use][0]==2*real
   checks.append((len(ans),use,real))
  ans.append((task,x,a!=d,y))
 return (r,ans),checks
def both(job):
 i,g=job
 fun=V.memory if g==30 else V.stream
 # Extra reference: same fresh root, first-round weights. No mixing of outcomes.
 row=fun(job);g2=V.gate;V.gate=first;V.modes=('learn',)
 cmp=fun(job);V.modes=modes;V.gate=g2
 row['prior']=cmp['learn'];return row
def initnew():
 global first
 V.init('regate.json');first=rd('gate.json')
if __name__=='__main__':
 check()
 put('A_LOCK.json',{k:digest(k) for k in ['A_RECHECK.md','reA.py','FROZEN.json','av.pkl','sv.pkl','trainA.json']})
 with Pool(11,initializer=V.init,initargs=('gate.json',)) as p:
  data=batch(p,'artfull',onpolicy,range(1536))
 rows=[r for r,_ in data]
 with open('art.pkl','xb') as f:pickle.dump(rows,f)
 put('regate.json',fitA(rows));stamp('on-policy matches',sum(len(k) for r,k in data))
 put('A_CONFIRM.json',{k:digest(k) for k in ['A_LOCK.json','art.pkl','artfull.pkl','regate.json']})
 with Pool(11,initializer=initnew) as p:
  batch(p,'arv',both,[(i,30) for i in range(512)])
  batch(p,'srv',both,[(i,33) for i in range(256)])
