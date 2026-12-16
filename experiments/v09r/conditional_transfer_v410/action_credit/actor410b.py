"""Portable follow-up. All integration relies on personal whole-program tests, not on model certainty."""
from pathlib import Path
from actor410 import Actor
from reader410 import sym
from router410b import Router,retained
class FeedbackActor(Actor):
 def __init__(self,folder,source,track):
  super().__init__(folder,source,track);self.router=Router(Path(folder)/'route410b.npz')
 def after_failure(self,trace,goal,options):
  dec=super().after_failure(trace,goal,options).dec
  return Preparation(dec,self.router.plans(dec,options))
class Preparation:
 def __init__(self,dec,plans):self.dec=dec;self.plans=plans
 def start(self,role='mixed'):
  q=self.dec.qs['direct3'] if role=='direct3' else self.dec.q
  return Trial(q,self.plans[role],role)
class Trial:
 def __init__(self,q,tab,role):self.q=q;self.tab=tab;self.role=role
 def after_probe(self,receipt):
  self.obs=receipt;self.a=int(self.tab[sym(receipt)]);return self.a
 def after_two_whole_tests(self,one,two):
  return retained(self.role,self.q,self.a,self.obs[1],one[1],two[1])

