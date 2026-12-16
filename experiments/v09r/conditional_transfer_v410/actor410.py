"""Portable frozen decision module for a single failure investigation; simulator-free."""
from pathlib import Path
import numpy as np
from agent409 import Policy as Earlier
from learner407 import design
from reader410 import Head,Decision,sym
class Actor:
 def __init__(self,folder,source,track):
  folder=Path(folder);self.prev=Earlier(folder,source,track);pf=f'{source}_{track}'
  self.head=Head(folder/(pf+'_full.npz'));self.archive=Head(folder/(pf+'_archive.npz'))
 def slate(self,trace,submitted,goal,legal,rng):
  return self.prev.slate(trace,submitted,goal,legal,rng)[0]
 def after_failure(self,trace,goal,options):
  x=design(trace,goal,options);scene=self.prev.bank.from_public(trace,goal,options);d=scene.v-scene.v[:,scene.direct,None]
  gain=np.einsum('r,rqo,ra->qoa',scene.w,scene.p,d,optimize=True).max(2).sum(1)
  q=int((gain+scene.f@self.prev.residual).argmax())
  return Prepared(Decision(scene,x,q,self.head,self.archive))
class Prepared:
 def __init__(self,dec):self.dec=dec
 def start(self,role='cross'):
  return Single(self.dec.qs[role],self.dec.noms[role],role in ('direct3','old_direct3'))
class Single:
 def __init__(self,q,table,repeat):self.q=q;self._table=table;self.repeat=repeat
 def after_probe(self,receipt):
  self._probe=receipt[1];self.a=int(self._table[sym(receipt)]);return self.a
 def after_two_whole_tests(self,first,second):
  return self.a if first[1]+second[1]+(self._probe if self.repeat else 0)>0 else -1

