from pathlib import Path
import pickle
from adapter404 import Model,Edit
from program402 import pid
from recipient404 import measured
class Recipient:
 def __init__(self,folder,source,track):
  self.p=Path(folder);self.agent=Model(folder,source,track)
  with (self.p/'recipient_head.pkl').open('rb') as f:self.cal=pickle.load(f)
  with (self.p/'donor_questions.pkl').open('rb') as f:self.mem=pickle.load(f)[source,track]
 def begin(self,public,ordinary,goal,legal):return Current(self,public,ordinary,goal,legal)
class Current:
 def __init__(self,root,x,b,g,legal):
  a=root.agent;ep=a.task(x,b,g,legal);self.ep=ep;self.x=x;self.g=g;self.cal=root.cal;m=[list(pid(v)) for v in ep.ep.menu];es=a.bank.propose(x,g,m,legal,4);p=a.reader.public_choose(x,g,m,es,0);self.base=p['base'];s=p['rich'];self.wants_trial=s>=7;self.template=es[s-7] if self.wants_trial else None;self.parent=self.template['p'] if self.wants_trial else self.base;self.same=m[self.parent]==m[self.base];self.rule=root.mem[self.template['donor']] if self.wants_trial else None
 def enact(self,slot):
  if slot==0:return self.ep.enact(self.base)
  if slot==1 or not self.wants_trial:return self.ep.enact(self.parent)
  z=self.template;return Edit(self.ep.enact(self.parent),z['t'],z['a'],z['b'])
 def after_practice(self,ref,actual_three):
  v=measured(actual_three,ref,self.g,self.template,self.rule);choices,means=self.cal.decide(self.x,self.template,self.same,v);return choices,means,v
