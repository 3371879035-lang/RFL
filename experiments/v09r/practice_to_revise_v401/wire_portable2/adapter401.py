"""Inference only: historic weights + public state + actual experimental receipts. No simulator, optimizer or torch."""
from pathlib import Path
import json,pickle
import numpy as np
from policy400 import prep,state,design,Decision,LIVE
from policy401 import CLOSE,WAIT
from interpret401 import estimate,confirm
from course401 import ctx,course,measured,PathReader,SPAN,D,actions
def util(r,v,g):return -1 if r&~v else int(bool(g&v&~r))
def val(f):return json.loads(f.read_bytes())
class Agent:
 def __init__(self,bundle,source,track,controller='selected'):
  base=Path(bundle);p=base/str(source)/track;w=np.load(p/'early.npz');self.old=Decision({k:[(w[f'{k}{j}w'],w[f'{k}{j}b']) for j in range(3)] for k in ('first','late')},bool(w['paired'].item()))
  with (p/'learnt.pkl').open('rb') as f:self.ch=pickle.load(f)
  with (p/'reader.pkl').open('rb') as f:self.read=pickle.load(f)
  name=val(p/'info.json')['selected'] if controller=='selected' else controller;self.chain=None if name=='first_only' else self.ch['models'][name];self.paths=base/'paths'
 def begin(self,public_features,ordinary_first,goal,legal):
  x=prep(np.asarray(public_features),ordinary_first,goal,np.asarray(legal));e=self.old.early(x,ordinary_first,legal,True);return Episode(self,x,int(e),goal)
class Episode:
 def __init__(self,agent,x,e,g):self.ag=agent;self.x=x;self.first_request=e;self.g=g;self.depth=0;self.closed=False;self.chain=agent.chain
 def encode(self,clock,ob,requested,delivered,initial):
  st=state(ob,delivered[-1],delivered[4],requested[-1],initial);z=design(self.x,self.first_request,clock,st,np.zeros(LIVE,'f'),1);return np.r_[z[:131],self.ag.old.late(z)].astype('f')
 def act(self,clock,ob,requested,delivered,initial):
  if self.closed or self.chain is None:return int(ob[9])
  op=int(self.chain.step(self.encode(clock,ob,requested,delivered,initial),self.depth))
  if op==WAIT:self.depth+=1
  else:self.closed=True
  return op if op<4 else int(ob[9])
 def execute_tested(self,choice,ordinary_now):
  self.chain=self.ag.ch['inc'];self.depth=0;self.closed=choice!=WAIT
  return int(choice) if choice<4 else int(ordinary_now)
 def question(self,clock,ob,requested,delivered,initial,method='adaptive'):
  X=self.encode(clock,ob,requested,delivered,initial);md=self.ag.ch;B,_=md['bank'].context(X,md['R']);q,_=B.query()
  x=ctx(ob,self.first_request,self.g,requested[-1],delivered[-1],B.prior,md['R'].raw(X));return Question(self.ag,B,q,x,X,clock,self.g,method)
class Question:
 """Options 0..3=one request then ordinary; 4=ordinary from now; 5=ordinary for this tick then the stored incumbent from its first head. Each triple needs a fresh shared suffix. Receipts: (terminal_bits,public_trace,submitted_requests)."""
 def __init__(self,ag,B,q,x,X,cut,g,method):
  self.ag=ag;self.B=B;self.q=q;self.x=x;self.X=X;self.cut=cut;self.g=g;self.method=method;self.opts=actions(B.n);self.net=None if method=='adaptive' else PathReader.load(ag.paths,method)
 @property
 def first_comparison(self):return self.q,WAIT
 def evidence(self,ref,l,r):
  dy=util(ref,l[0],self.g)-util(ref,r[0],self.g);return measured(l[1],r[1],dy,self.cut).astype(int),course((l[1],l[2]),(r[1],r[2]),self.cut)
 def nominate(self,ref,l,r):
  obs,zz=self.evidence(ref,l,r);self.obs=obs;self.z=zz
  if self.net is None:
   self.v,self.w,_=estimate(self.ag.read,self.B,self.X,self.q,obs,'read');self.proposal=max(self.opts,key=lambda a:self.v[a])
  else:
   self.v=self.net.predict(self.x,self.q,self.opts,False,obs,np.zeros(3),zz,np.zeros((SPAN,D),'f'),self.B.prior);self.proposal=self.opts[int(np.argmax(self.v[:,0]))]
  return self.proposal,CLOSE
 def decide(self,ref,l,r):
  o,z=self.evidence(ref,l,r);p=self.proposal
  if self.net is None:forecast,_=confirm(self.ag.read,self.B,self.w,self.B.prior,self.v,p,self.obs,o,'read')
  else:forecast=self.net.predict(self.x,self.q,[p],True,self.obs,o,self.z,z,self.B.prior)[0,0]
  return p if forecast>0 else CLOSE
