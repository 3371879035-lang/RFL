"""Stateful feedback learner. The application, not this model, must execute every requested program."""
from pathlib import Path
import copy,pickle,numpy as np
from adapter403 import Model as Generator,Edit
from program402 import pid
from value405 import Static,Experience,facts,u,choose,witness,router_x,fresh_adjust
def rd(path):
 with Path(path).open('rb') as f:return pickle.load(f)
def act(Y,c):return choose(u(Y),c.unique)
class Learner:
 def __init__(self,folder,source,track,state=None):
  p=Path(folder);d=p/str(source)/track;self.generator=Generator(p,source,track,'component_core');self.bank=rd(d/'experience.pkl');self.reader=rd(p/'public_model.pkl');self.rules=rd(p/'donor_questions.pkl')[source,track];self.live,self.keepmem,self.net,self.memory,self.tag=rd(state or (d/'value405.pkl'))
 def task(self,x,ordinary,goal,legal):
  base=self.generator.begin(x,ordinary,goal,legal);m=[list(pid(a)) for a in base.ep.menu];proposals=self.bank.propose(x,goal,m,legal,4);st=Static(x,goal,m,proposals,self.reader);return Case(self,base,st)
 def fit_readers(self):self.net.seal()
 def propose_default(self,tag):
  self.challenge=(self.net.pre.W.copy(),copy.deepcopy(self.memory),tag);self.advantage=0.;self.reviews=0
 def review_options(self,c):
  w,mem,_=self.challenge;new=act(self.net.prevalue(c.st,mem.read(c.st),w),c.st);return c.first,new
 def record_review(self,c,reference,current,candidate):
  self.advantage+=float(u(facts(reference,candidate['bit'],c.st.g))-u(facts(reference,current['bit'],c.st.g)));self.reviews+=1
 def finish_review(self):
  assert self.reviews>0
  if self.advantage>0:self.live,self.keepmem,self.tag=self.challenge;return True
  return False
 def save(self,path):
  with Path(path).open('xb') as f:pickle.dump((self.live,self.keepmem,self.net,self.memory,self.tag),f,protocol=5)
class Case:
 def __init__(self,owner,base,st):
  self.model=owner;self.base=base;self.st=st;self.rule=owner.rules[st.z['donor']] if st.z else None;self.km=owner.keepmem.read(st);self.mem=owner.memory.read(st);self.pv=owner.net.prevalue(st,self.km,owner.live);self.first=act(self.pv,st);self.features=st.features(self.km);self.ob=None
 def enact(self,slot):
  st=self.st
  if slot<2 or st.z is None:return self.base.enact(st.b if slot==0 else st.p)
  q=st.z;return Edit(self.base.enact(st.p),q['t'],q['a'],q['b'])
 def after_first(self,reference,actual,explore=None,coin=0.5):
  self.y0=facts(reference,actual['bit'],self.st.g);self.offer=bool(not self.y0[2] and self.st.z is not None);self.rx=router_x(self.st,self.mem,self.first,self.y0);self.adv=self.model.net.route(self.rx)
  # Caller may choose the preregistered randomised training probabilities; evaluation uses the learned route.
  self.p=(float(self.adv>0) if explore is None else float(explore(self.adv)));self.paid=bool(self.offer and coin<self.p);self.rows=[(self.st,self.km,self.first,self.y0)]
  return 'paired' if self.paid else 'two ordinary jobs'
 def read_pair(self,reference,three):
  self.ob=witness(self.st,three,reference,self.rule);Y=self.model.net.postvalue(self.st,self.mem,self.ob,True);self.greedy=act(Y,self.st);self.rows.extend((self.st,self.km,idx,self.ob[0][idx]) for idx in self.st.unique);return self.greedy
 def fresh_slot(self,coin,index):
  return self.first if coin>.35 else self.st.unique[index%len(self.st.unique)]
 def read_fresh(self,two):
  H=[(self.features[self.first],self.y0-self.pv[self.first])]
  for job,slot,reference,actual in two:
   yy=facts(reference,actual['bit'],job.st.g);H.append((job.features[slot],yy-job.pv[slot]));self.rows.append((job.st,job.km,slot,yy))
  vals=fresh_adjust(self.features,self.pv,H);self.greedy=act(vals,self.st) if not self.y0[2] else self.first;return self.greedy
 def learn_from_revisit(self,selected,reference,actual):
  Y=facts(reference,actual['bit'],self.st.g);n=self.model.net
  for st,mm,i,y in self.rows:n.preadd(st,mm,i,y)
  n.preadd(self.st,self.km,selected,Y)
  if self.paid:
   n.postadd(self.st,self.mem,self.ob,selected,Y);d=u(self.ob[0]);self.model.memory.add(self.st,[d[1]-d[0],d[2]-d[1],self.ob[2],self.ob[1][1,-3]])
  if self.offer and 0<self.p<1:n.routeadd(self.rx,self.paid,self.p,float(u(Y)-u(self.y0)))

