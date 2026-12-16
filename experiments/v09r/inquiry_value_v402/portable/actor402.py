"""Deploy a learned failure investigation. Inputs are public experience, subsequent test receipts and ordinary observations only."""
from pathlib import Path
import pickle,numpy as np
from policy400 import prep,state,design,LIVE,Decision
from program402 import Belief,observed,canon,pid
from hypothesis402 import calc,whole
def later(x,e,t,o,sub,did,initial,decision):
 z=design(x,e,t,state(o,did[-1],did[4],sub[-1],initial),np.zeros(LIVE,'f'),1);return np.r_[z[:131],decision.late(z)].astype('f')
class Executing:
 def __init__(self,context,program):self.ctx=context;self.program=program;self.early=program[0];self.depth=0;self.done=(program[1]==0)
 def next(self,clock,frame,submitted,delivered,initial_public):
  n=int(frame[9]);l=self.program[1]
  if self.done:return n
  x=later(self.ctx.x,self.early,clock,frame,submitted,delivered,initial_public,self.ctx.agent.old)
  if isinstance(l,int):
   op=int(self.ctx.agent.late.step(x,self.depth))
   if op==5:self.depth+=1;return n
   self.done=True;return op if op<4 else n
  op=l.action(x,n)
  if op<0:return n
  self.done=True;return int(op)
class PublicEpisode:
 def __init__(self,agent,public,base,goal,legal):
  self.agent=agent;self.goal=goal;self.x=prep(np.asarray(public),base,goal,legal);e=agent.old.early(self.x,base,legal,True);self.pre,menu=agent.gen.menu(self.x,base,e,legal);self.original=agent.start.choose(self.x,base,e,legal);self.menu=[self.original,*menu]
 def enact(self,slot=0):return Executing(self,self.menu[slot])
 def after(self,actual):
  if actual['bit']&self.goal:return None
  x=observed(self.pre,self.menu,actual,self.goal);B=Belief(x,canon(self.menu),self.agent.mom,self.agent.freq);return Inquiry(self,B)
class Inquiry:
 def __init__(self,episode,B):
  self.ctx=episode;self.B=B;self.Z=calc(B.c,B.pairs,B.m,B.C,B.R)
 def select(self,method='practical',draw=None):
  B=self.B;Z=self.Z
  if method=='uniform_draw':q=int(draw)
  elif method=='explanation':q=int(np.argmax(Z['features']@self.ctx.agent.expl))
  elif method=='covariance':q=int(np.argmax(Z['inf']))
  elif method in ('practical','confirm_only'):q=int(np.argmax(self.ctx.agent.ask.predict(B)))
  else:raise ValueError(method)
  return Probe(self,method,q)
class Probe:
 def __init__(self,ins,method,q):
  self.ins=ins;self.method=method;self.q=q;self.pair=tuple(map(int,ins.B.pairs[q]))
 def nominate(self,delta):
  B=self.ins.B;self.p,self.m,self.C=B.first(self.q,delta,self.method!='confirm_only');return self.p
 def keep(self,delta):
  B=self.ins.B;d=np.eye(7)[self.p]-np.eye(7)[0];self.after,self.afterC=whole(self.m,self.C,B.R,d,delta);self.keeper=int(self.p if self.after[self.p]>self.after[0] else 0);return self.keeper
class Agent:
 def __init__(self,old,late,snapshot,expl=None):
  self.old,self.late,self.start,self.gen,self.ask,self.mom,self.freq,self.expl=old,late,snapshot['start'],snapshot['generator'],snapshot['ask'],snapshot['moment'],snapshot['freq'],expl
 def begin(self,public,ordinary_request,goal,legal):return PublicEpisode(self,public,ordinary_request,goal,legal)
 @classmethod
 def load(cls,path):
  # Load only a locally produced, trusted checkpoint.
  p=Path(path)
  with np.load(p/'early.npz') as z:
   weights={k:[(z[k+str(i)+'w'],z[k+str(i)+'b']) for i in range(3)] for k in ('first','late')};old=Decision(weights,bool(z['paired'].item()))
  with (p/'actor.pkl').open('rb') as f:late,snap,ex=pickle.load(f)
  return cls(old,late,snap,ex)

