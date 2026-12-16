"""Standalone chronological actor: the environment, not this actor, executes each named trial."""
from pathlib import Path
import numpy as np
from actor411 import Actor as Previous
from decision411 import Question
from memory412 import local,keep2,keep3,links,pending,choose,after_features,pack_public
class Agent:
 def __init__(self,folder,source,track,role='full'):
  if role not in ('full','v411','pre','recipient_only','unlinked','similar'):raise ValueError('The time-yoked random role is a research comparator, not an autonomous policy.')
  self.role=role;self.base=Previous(folder,source,track)
  with np.load(Path(folder)/'recheck_weights.npz',allow_pickle=False) as z:self.W={n:z[n] for n in z.files}
  self.start_panel()
 def start_panel(self):self.index=0;self.pool=[];self.linked=None
 def slate(self,*args):return self.base.slate(*args)
 def start_failure(self,case_id,trace,goal,options):
  ix=self.index%6;self.index+=1
  if ix==0:self.pool=[];self.linked=None
  return Task(self,self.base.after_failure(trace,goal,options).ct,case_id,ix)
class Task:
 def __init__(self,agent,context,key,ix):self.a=agent;self.ct=context;self.key=key;self.slot=ix;self.q=context.q
 def after_probe(self,receipt,process):
  self.o=tuple(receipt);self.ofp=np.asarray(process);self.s=self.ct.first(receipt)[0];return (self.key,self.s)
 def after_second(self,receipt,process):
  self.y=tuple(receipt);self.yfp=np.asarray(process);qu=Question(self.ct,self.o,self.y);sc=qu.score(self.a.base.w['full'],'full');self.b0=qu.pick(sc);self.pub=pack_public(self.ct,sc,self.b0,self.o,self.y)
  a=self.a;role=a.role;self.b=self.b0;self.ret=None
  if self.slot==4:
   opts=links(a.pool,self.pub);indices,plans=choose(self.pub,opts,a.W,list(range(len(opts))));i=indices[role];self.link=None if i<0 else (opts[i],plans[i])
   if self.link is not None:self.b=self.link[0]['j']
  if self.slot==5 and a.linked is not None:
   lk,p,fp=a.linked;pre=p['pre'];post=p['old']+after_features(lk,fp)@a.W['post'];cost=local(self.pub,self.b0)@a.W['local'][:,0]
   go=(post[0]>cost if role=='full' else pre[0]>cost if role=='pre' else p['old'][0]>cost if role=='unlinked' else fp[4]>0 if role=='similar' else False)
   self.forecast=dict(before=pre.tolist(),after=post.tolist(),ticket_price=float(cost))
   if go:self.ret=(lk['mem']['seq'],lk['mem']['j']);return self.ret
  return (self.key,self.b)
 def after_ticket(self,receipt,process):
  if self.ret is not None:
   old,j=self.ret;return {self.key:int(keep2(self.pub)),old:int(j if receipt[1]>0 else -1)}
  k=keep3(self.pub,self.b,receipt);fp=np.asarray(process)
  if self.slot<4:self.a.pool.extend(pending(self.pub,self.b,k,self.key,[(self.q,self.o,self.ofp),(self.s,self.y,self.yfp),(self.b,receipt,fp)]))
  elif self.slot==4:self.a.linked=(self.link[0],self.link[1],fp) if self.link else None
  return {self.key:int(k)}
