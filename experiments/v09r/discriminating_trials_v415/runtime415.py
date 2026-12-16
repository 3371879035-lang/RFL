"""Portable inquiry step. The caller alone can run an environment trial and supply its receipt."""
from features414 import programs,encode,symbol
class Inquiry:
 def __init__(self,model,failed_public_trace,goal,six_legal_atoms,q,actual_first_receipt):
  self.opts=six_legal_atoms;self.ps=programs(self.opts);self.q=int(q);self.u0=int(actual_first_receipt[1]);ctx,x=encode(failed_public_trace,goal,self.opts,self.ps)
  self.p=model.propose(ctx,x,self.q,symbol(actual_first_receipt));self.a=self.p['a'];self.b=None
 def rules(self,k):return [self.opts[i] for i in self.ps[k]] if k>=0 else []
 def question(self):
  f=self.p;return dict(trial=self.rules(self.a),precommitted=self.rules(f['pre']),alternative=self.rules(f['other']),forecasts=[dict(symbol=o,probability=float(f['mass'][o]),alternative_minus_pre=float(f['gap'][o]),would_test=self.rules(int(f['route'][o]))) for o in range(16)])
 def after_actual_probe(self,receipt):
  self.u1=int(receipt[1]);self.b=int(self.p['route'][symbol(receipt)]);return self.rules(self.b)
 def after_actual_followup(self,receipt):
  if self.b is None:raise ValueError('A real probe receipt must precede the follow-up.')
  a,b,q,u1,u0,u2=self.a,self.b,self.q,self.u1,self.u0,int(receipt[1]);ta=u1+(a==q)*u0;na=1+int(a==q)
  if a==b:return self.rules(a) if ta+u2>0 else []
  tb=u2+(b==q)*u0;nb=1+int(b==q)
  if tb>0 and tb*na>ta*nb:return self.rules(b)
  return self.rules(a) if ta>0 else []

