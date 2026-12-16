"""Standalone V414 research component. Caller supplies observed public slate, pays trials, and returns their receipts."""
from actor414 import *
from features414 import programs,encode,symbol
def retained(q,oq,a,oa,b,ob):
 sa=oa[1]+(q==a)*oq[1];na=1+int(q==a)
 if a==b:return a if sa+ob[1]>0 else -1
 sb=ob[1]+(q==b)*oq[1];nb=1+int(q==b)
 return b if sb>0 and sb*na>sa*nb else a if sa>0 else -1
class Inquiry:
 def __init__(self,model,ordinary_trace,public_goal,six_atoms,q,first_receipt):
  self.atoms=six_atoms;self.programs=programs(six_atoms);self.q=q;self.o=first_receipt
  x,A=encode(ordinary_trace,public_goal,six_atoms,self.programs);pi,p=model.law(x,A);self.w=observe(pi,p,q,symbol(first_receipt));self.p=p
  self.search=plan(p,self.w,q,first_receipt[1]);self.a=self.search['a']
 def code(self,i):return [list(self.atoms[k]) for k in self.programs[i]] if i>=0 else []
 def propose(self):return self.code(self.a)
 def follow(self,observed):
  self.oa=observed;self.b=int(self.search['branch'][self.a,symbol(observed)]);return self.code(self.b)
 def finish(self,observed):
  return self.code(retained(self.q,self.o,self.a,self.oa,self.b,observed))

