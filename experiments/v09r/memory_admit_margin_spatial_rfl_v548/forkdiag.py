"""Post-lock attribution only: one forced first divergence, later decisions local. No parameter changes."""
import pilot as V
from pilot import *
def case(job):
 g,i,path=job;r=root(P,g,i);V.gate=rd(path)
 c,H,q=warm(r);out=[]
 for b in range(1,6):
  t=b*10000;left=1024;actq=q;log=[];cause=None
  while left:
   v=play(c,t+len(log),actq,left);left-=v['n']
   if v['y'] is None:break
   log.append(v['y']);H=(H+[packet(actq,v,b)])[-L:]
   if left:
    actq=act(H,b,left,'go','learn')
    if cause is None:
     loc=[u for u in H if u[2]==b];C=proposals(loc)[0]
     local=plain(T.w,'r',loc,C,b,False)
     if actq!=local:
      D,x,heur=request(H,b,loc,C,left)
      assert x@V.gate['go']['w']>0 and actq in D
      def fork(a):return cap(log)+cap(run(c,t+len(log),a,H,b,'clear',left)[2])
      cause=dict(dropped=local not in D,history=actq==D[-1],full=len(C)==8,would_accept=heur,
           step=len(log),remaining=left,pred=x@V.gate['go']['w'],clear=fork(local),single=fork(actq))
  if cause==None:cause=dict(clear=cap(log),single=cap(log),step=0)
  out.append(dict(**cause,actual=cap(log)))
 return out
if __name__=='__main__':
 check()
 with Pool(5,initializer=V.init) as p:
  for group,w in [(20,'gate.json'),(30,'regate.json')]:
   batch(p,'first'+str(group),case,[(group,i,w) for i in range(512)])

