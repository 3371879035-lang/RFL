"""Callable frozen feedback learner; two separate evaluated entry points, not a claimed joint deployment."""
from pathlib import Path
import pickle,numpy as np
from adapter403 import Model as Upstream,Edit
from component403 import find_steps,fx,val
from process403 import SENSORS
from program402 import pid,totalu
from inquire404 import CrossExam
def loadfile(p):
 with p.open('rb') as f:return pickle.load(f)
class Model:
 def __init__(self,folder,source,track):
  self.p=Path(folder);self.i=source;self.k=track;d=self.p/str(source)/track
  self.parent=Upstream(self.p,source,track,'component_core');self.policy=loadfile(d/'practice.pkl');self.bank=loadfile(d/'experience.pkl');self.reader=loadfile(self.p/'public_model.pkl');self.admit=loadfile(d/'admitted.pkl')
 def task(self,x,b,goal,legal):return self.parent.begin(x,b,goal,legal)
 def localize(self,inv):
  # Precondition: the caller already executed the first complete parent comparison and called inv.receive.
  j,c,p0,post,dy,orig,alt=inv.firstdata;t=5+c//5;dim=int(SENSORS[c%5]);sg=1 if post[1]>post[3] else 3;ts=find_steps(orig,alt,t);R=[]
  for u in ts:
   _,y=fx(orig,alt,t,dim,sg,u,ts,inv.task.ep.goal,dy,p0,post);R.append(dict(u=u,a=int(orig['sub'][u]),b=int(alt['sub'][u]),xf=y))
  return Experiment(inv.task,self.policy,j,t,dim,sg,R) if R else None
 def ordinary(self,x,b,goal,legal,mode='admitted_rich',draw=0):
  t=self.task(x,b,goal,legal);m=[list(pid(p)) for p in t.ep.menu];es=self.bank.propose(x,goal,m,legal,4);choices=self.reader.public_choose(x,goal,m,es,draw);idx=choices[mode] if mode not in ('admitted_rich','admitted_struct') else choices[mode[9:] if self.admit[mode[9:]] else 'base']
  if idx<7:return idx,t.enact(idx),choices,es
  z=es[idx-7];return idx,Edit(t.enact(z['p']),z['t'],z['a'],z['b']),choices,es
class Experiment:
 def __init__(self,task,pol,j,t,dim,sg,R):
  self.task,self.j,self.t,self.dim,self.sg=task,j,t,dim,sg;self.exam=CrossExam(pol,R,sg);self.R=R
 def enact(self,k,p):
  if p in (0,1):return self.task.enact(self.j if p else 0)
  r=self.R[k];return Edit(self.task.enact(self.j if p==3 else 0),r['u'],r['b' if p==3 else 'a'],r['a' if p==3 else 'b'])
 def actual(self,ref,four):
  return dict(Y=[totalu(ref,p['bit'],self.task.ep.goal) for p in four],S=[val(p,self.t,self.dim) for p in four])
 def first(self,ref,four):return self.exam.first(self.actual(ref,four))
 def second(self,ref,four):return self.exam.second(self.actual(ref,four))
 def confirm(self,ref,orig,nom):return self.exam.whole(dict(Y=[totalu(ref,b['bit'],self.task.ep.goal) for b in (orig,nom)]))
