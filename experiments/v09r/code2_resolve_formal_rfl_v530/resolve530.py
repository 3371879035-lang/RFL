from core529 import State
from diag530 import extra
class Resolve(State):
 def menu(self):
  Q=super().menu()
  if not self.log or self.left<5 or self.last['bit']!=2 or len(self.plan)==1 or self.chain_ready():return Q
  new=[q for q in extra(self.plan,self.last) if q not in Q and q not in self.use and (self.ab!='single' or len(q)<2)]
  slots=[j for j,q in enumerate(Q) if j and q and q not in self.use]
  n=min(len(slots),len(new))
  if n:
   for j,q in zip(slots[-n:],new[:n]): Q[j]=q
  return Q
