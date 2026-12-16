"""Portable NumPy runtime. Caller supplies public experience and actual trial receipts, never counterfactual truth."""
from pathlib import Path
import pickle,numpy as np
from actor402 import Agent
from program402 import canon,sta,totalu
from process403 import Path as Reader,feature,events,signatures,SENSORS,M
from component403 import find_steps,fx,val
def choose(W,x,m):
 if W is None:return 0
 ids=np.flatnonzero(canon(m)==np.arange(len(m)));return int(ids[np.argmax((x@W)[ids])])
class Model:
 def __init__(self,folder,source,track,stage='last'):
  p=Path(folder);d=p/str(source)/track;self.base=Agent.load(d)
  with (d/(stage+'.pkl')).open('rb') as f:self.snap=pickle.load(f)
  with (p/str(source)/'component.pkl').open('rb') as f:self.skill=pickle.load(f)
 def begin(self,public,ordinary,goal,legal):
  ep=self.base.begin(public,ordinary,goal,legal);old=ep.menu[:];i=choose(self.snap['default'][0],sta(ep.pre),old);ep.original=old[i];ep.menu=[ep.original,*old[1:]];return Task(self,ep)
class Task:
 def __init__(self,model,ep):self.model=model;self.ep=ep
 def enact(self,slot=0):return self.ep.enact(slot)
 def after(self,actual):
  ins=self.ep.after(actual)
  if ins is None:return None
  s=self.model.snap;loc=s['store'].lookup(feature(self.ep,actual,ins),signatures(self.ep.menu));return Investigation(self,Reader(loc,ins.B,s['cal'],s['beta']))
class Investigation:
 def __init__(self,task,reader):self.task,self.r=task,reader;self.last=None;self.firstdata=None
 def ask(self,mode='verified',uniform=None,follow=None):
  if follow is None:self.last=self.r.issue(mode,uniform)
  else:
   j,c,sg=follow;self.last=(j,c,sg,self.r.forecast(j,c))
  j,c,s,p=self.last;return dict(plan=int(j),tick=5+c//5,channel=int(SENSORS[c%5]),coordinate=int(c),sign=int(s),distribution=p)
 def receive(self,reference,trial,baseline,mode='verified'):
  j,c,s,p=self.last;g=self.task.ep.goal;dy=totalu(reference,trial['bit'],g)-totalu(reference,baseline['bit'],g);y=int(events(trial,baseline)[c])
  if mode=='scalar':read=None
  elif mode=='other':read,_=self.r.local.other(j,c,dy,self.r.step)
  else:read=y
  self.r.read(j,c,dy,read);post=self.r.forecast(j,c)
  if self.r.step==1:self.firstdata=(j,c,p,post,dy,baseline,trial)
  return y,post
 def nominate(self):return self.r.nominate()[0]
 def retain(self,nominee,reference,trial,original,read=True):
  g=self.task.ep.goal;dy=totalu(reference,trial,g)-totalu(reference,original,g);return self.r.keep(nominee,dy,read)[0]
 def propose_component(self,random_choice=0,method='factual'):
  j,c,pre,post,dy,o,alt=self.firstdata;t=5+c//5;k=int(SENSORS[c%5]);sg=int(1 if post[1]>post[3] else 3);ts=find_steps(o,alt,t);rows=[]
  if not ts:return None
  for u in ts:
   xs,xf=fx(o,alt,t,k,sg,u,ts,self.task.ep.goal,dy,pre,post);rows.append(dict(u=u,a=int(o['sub'][u]),b=int(alt['sub'][u]),xs=xs,xf=xf))
  used,_=self.task.model.skill.issue(rows,random_choice);ri=used[method];return Component(self.task,j,t,k,sg,method,ri,rows[ri])
class Edit:
 def __init__(self,stream,u,a,b):
  self.stream=stream;self.u=u;self.a=a;self.b=b;self.early=b if u==4 and stream.early==a else stream.early
 def next(self,clock,frame,submitted,delivered,initial_public):
  op=self.stream.next(clock,frame,submitted,delivered,initial_public);return int(self.b if clock==self.u and op==self.a else op)
class Component:
 def __init__(self,task,j,t,k,sg,method,ri,row):self.task,self.j,self.t,self.k,self.sg,self.method,self.ri,self.row=task,j,t,k,sg,method,ri,row
 def enact(self,s):
  if s in (0,1):return self.task.enact(self.j if s else 0)
  row=self.row;reverse=s==3;return Edit(self.task.enact(self.j if reverse else 0),row['u'],row['b' if reverse else 'a'],row['a' if reverse else 'b'])
 def nominate(self,reference,paths):
  # paths in order: original, alternative, insert, remove.
  self.row['tests']=[dict(Y=[totalu(reference,v['bit'],self.task.ep.goal) for v in paths],S=[val(v,self.t,self.k) for v in paths])];self.p,self.mu=self.task.model.skill.nominate(self.method,self.row,self.sg);return self.p
 def retain(self,reference,original,nominee):
  u=lambda bit:totalu(reference,bit,self.task.ep.goal);return self.task.model.skill.keep(self.method,self.mu,u(nominee)-u(original),self.p)[0]

