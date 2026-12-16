"""Frozen NumPy actor. Only public trajectory / a receipt from the caller's actual run enters each stage."""
from pathlib import Path
import numpy as np
from agent409 import Policy as Earlier
from reader410 import Head
from decision411 import Context,Question,samekeep
from policy411 import weights,propose,MATCH
from commit411 import promised
class Actor:
 def __init__(self,folder,source,track):
  folder=Path(folder);p=f'{source}_{track}';self.prev=Earlier(folder,source,track);bank=self.prev.bank
  with np.load(folder/(p+'.npz'),allow_pickle=False) as f:raw=f['Y'][:,3:,:,1].transpose(0,2,1).astype(float)
  self.md=bank,self.prev.residual,Head(folder/(p+'_full.npz')),raw,{int(v):j for j,v in enumerate(bank.ids)}
  self.w=weights(folder/'freeze.npz')
 def slate(self,trace,submitted,goal,legal,rng):
  return self.prev.slate(trace,submitted,goal,legal,rng)[0]
 def after_failure(self,trace,goal,options):
  return Prepared(Context(trace,goal,options,*self.md),self)
class Prepared:
 def __init__(self,context,actor):self.ct=context;self.actor=actor
 def start(self,role='full',perm=None):
  return Session(self.ct,self.actor,role,perm)
class Session:
 def __init__(self,ct,actor,role,perm):
  if role not in (*MATCH,'advance','direct3','old_cross'):raise ValueError(role)
  if role=='yoked' and perm is None:raise ValueError('yoked requires a permutation issued before any trial')
  self.role=role;self.ct=ct;self.actor=actor;self.perm=perm if perm is not None else range(6)
  self.q=ct.direct if role=='direct3' else ct.q
 def after_probe(self,receipt):
  self.o0=tuple(receipt);s,c=self.ct.first(receipt)
  if self.role=='advance':
   self.committed=promised(self.ct,receipt,self.actor.md[0].p,self.actor.md[4],self.actor.w['full'])[0]
  self.s=self.ct.direct if self.role=='direct3' else c if self.role=='old_cross' else s
  return self.s
 def after_incumbent(self,receipt):
  self.o1=tuple(receipt);role=self.role
  if role in ('direct3','old_cross'):self.b=self.s
  elif role=='advance':self.b=self.committed
  else:
   self.case=Question(self.ct,self.o0,self.o1)
   self.b=propose(self.case,self.actor.w,self.o0,self.o1,self.perm)[role]
   if role=='full':self.forecast=self.case.promise(self.b)
  return self.b
 def after_challenge(self,receipt):
  if self.role=='full':self.posterior=self.case.post(self.b,receipt)
  return samekeep(self.q,self.o0[1],self.s,self.o1[1],self.b,receipt[1])
