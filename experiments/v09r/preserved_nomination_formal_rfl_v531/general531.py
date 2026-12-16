from core530 import *
from preserve531 import selection
def partial_edits(q,v):
 dest,fields={1:(1,(0,4,8)),2:(3,(2,5,8))}[v['bit']]
 out=[]
 for t,(x,r,b) in enumerate(zip(v['state'],v['request'],v['submitted'])):
  if b==dest:continue
  for j in fields:
   l=(*x,t)[j];band=(-100,l) if j in (2,8) else (l,100)
   for base in ([q] if len(q)<2 else [q[:1],q[1:]]):
    out.append(base+((r,j,*band,dest),))
 return list(dict.fromkeys(out))[:5]
class General(State):
 def menu(self):
  Q=self.base_menu()
  if not self.log or self.left<5 or self.last['bit'] not in (1,2) or len(self.plan)==1 or self.chain_ready():return Q
  new=[q for q in partial_edits(self.plan,self.last) if q not in Q and q not in self.use and (self.ab!='single' or len(q)<2)]
  slots=[j for j,q in enumerate(Q) if j and q and q not in self.use]
  n=min(len(slots),len(new))
  if n:
   for j,q in zip(slots[-n:],new[:n]):Q[j]=q
  return Q
 def choose(self):
  if self.log and self.left>=5 and self.name in ('r','s','d') and self.chain_ready():
   Q=self.menu()
   return Q[selection(self.name,self.estimate(Q,self.left),Q,self.last['bit'])['pick']],False
  return super().choose()
