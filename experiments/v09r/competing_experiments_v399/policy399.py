"""Use a saved feedback investigator before the next terminal is known; no simulator or evaluator calls in this interface.
x means the original public feature vector at the live decision. A receipt is about the request actually made."""
from pathlib import Path
from dataclasses import dataclass
from model399 import Bank,Embed,chan,evcode,design,norm,marginal,pick,torch,np,F,j
from study399 import point
@dataclass
class Question:
 x:object;n:int;g:int;b:int;c:int;r:int;q:int;other:int;ws:object;prior:object;menu:object
class Investigator:
 def __init__(self,checkpoint,k,config=None):
  path=Path(checkpoint);state=torch.load(path,map_location='cpu',weights_only=False)[k] # trusted locally trained checkpoint
  c=state['bank'];B=object.__new__(Bank);B.C=config or j(path.parent.parent/'start.json')['cfg'];B.x0,B.sd=c['mu'],c['sd'];B.rows=c['rows'];B.singles=c['singles']
  B.ids={v[0] for v in B.rows};B.sigs={(int(b),*map(int,z),*map(int,d),*map(int,nx)) for rt,x,n,b,z,d,nx in B.rows}
  B.rng=np.random.default_rng();B.rng.bit_generator.state=c['rng'];B.net=Embed(len(B.x0));B.net.load_state_dict(c['net']);B.net.eval();B.opt=torch.optim.AdamW(B.net.parameters(),lr=.002);B.opt.load_state_dict(c['opt'])
  # Received but not yet consolidated episodes remain buffered. Never promote them on load.
  B.rt,X,_,B.B,B.z,did,nxt=map(np.asarray,zip(*B.rows[:c['active_rows']]));B.ev=np.stack([evcode(B.z,did,nxt,i) for i in range(4)]);B.xn=(X-B.x0)/B.sd
  with torch.no_grad():B.embedding=B.net(torch.as_tensor(B.xn,dtype=torch.float32)).numpy();B.inv=float(1+F.softplus(B.net.scale));B.rho=B.net.rho().numpy().copy();B.channel=chan(B.rho)
  self.bank,self.link,self.cal=B,state['link'],state['cal']
 def ask(self,x,n,g,reference_outcome,ordinary_outcome,lottery,scheduled=False):
  B=self.bank;w=B.weight(x);base=B.baseL(n,reference_outcome,ordinary_outcome);r,q,_,_,cards=design(B,norm(w*base),n,g,reference_outcome,ordinary_outcome,lottery,scheduled);other=next(a for a in range(4) if a not in (n,q,r));return Question(x,n,g,reference_outcome,ordinary_outcome,r,q,other,w,base,cards)
 @staticmethod
 def actual_event(request,ordinary_end,probed_end,delivered,next_public,ordinary_next_public):
  return int((ordinary_end^probed_end)+4*(request==delivered)+8*(next_public!=ordinary_next_public))
 def decide(self,s,target_x,observations):
  # observations is a sequence of (issued diagnostic action, actual event); [] is exactly the no-answer comparator.
  B=self.bank;L=np.ones_like(s.ws)
  for a,evt in observations:L=L*B.obsL(s.n,a,evt)
  info=float(-np.log(max(1e-12,norm(s.ws*s.prior)@L)));p=point(B,'active' if observations else 'none',s.n,s.g,s.b,s.c,s.x,target_x,s.ws,B.weight(target_x),s.prior,L,info,self.link,self.cal)
  v=p['S'][s.r]@np.arange(-2,3);return dict(source=s.r if v>0 else s.n,source_expected=float(v),source_distribution=p['S'][s.r],target=p['open'],calibrated_target=p['adjusted'],detail=p)
 def followup(self,s,answer):
  B=self.bank;row=next(m for m in s.menu if m['q']==s.q);w=norm(s.ws*s.prior*B.obsL(s.n,s.q,answer));delta=B.delta(s.n,s.g,(s.b,s.c))[:,s.r]
  pay=np.bincount(B.ev[s.n,:,s.other],weights=w*delta,minlength=16)@B.channel;v=float(np.maximum(0,pay).sum()-max(0,w@delta));excluded=bool(row['rivals']) and all(h['p'][answer]==0 for h in row['rivals']);return s.other if v>1e-10 or excluded else None
 def observe_complete(self,root,x,n,reference,ends,delivered,next_classes):
  return self.bank.add(root,x,n,reference,ends,delivered,next_classes)
 def observe_ordinary(self,root,x,n,actual):self.bank.single(root,x,n,actual)
 def observe_transfer_trial(self,prior_decision,actual_deltas):
  # Called only AFTER the target program was physically tried and all four branches independently adjudicated.
  p=prior_decision['detail'];d=p['link']-p['P'];y=np.eye(5)[np.asarray(actual_deltas)+2];self.link.learn(p['fx'],np.sum(d*d),np.sum(d*(y-p['P'])));self.cal.learn(p['ft'],1,actual_deltas[p['alternate']]-p['pred'])
 def consolidate(self,updates):
  self.link.fit();self.cal.fit();return self.bank.fit(updates)
 def state(self):return dict(bank=self.bank.capture(),link=self.link,cal=self.cal)
