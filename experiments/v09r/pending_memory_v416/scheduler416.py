"""Portable chronological registry. Selection only receives cards, own paid receipts and public time."""
import json
import numpy as np
from card416 import keep
AR=('learn','book','uniform','balanced','repeat','myopic','likely')
def serial(x):
 if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 return x
def encode_json(x):return json.dumps(serial(x),ensure_ascii=False,separators=(',',':'),allow_nan=False)
class Registry:
 def __init__(self,model,seed):
  self.model=model;self.seed=seed;self.cards={};self.hist={a:{} for a in AR};self.cache={}
 def register(self,c):
  u=c['uid'];self.cards[u]=c
  for a in AR:self.hist[a][u]=[]
 def save(self):return encode_json(dict(seed=self.seed,cards=self.cards,hist=self.hist))
 @classmethod
 def restore(cls,model,s):
  d=json.loads(s);o=cls(model,d['seed']);o.cards=d['cards'];o.hist=d['hist'];return o
 def score(self,u,H,mask=False):
  h=H[0] if H else None;j=h['side'] if h else None;o=h['y'] if h and not mask else None
  key=(u,j,None if o is None else tuple(o))
  if key not in self.cache:self.cache[key]=self.model.score(self.cards[u],j,o)
  return self.cache[key]
 def value(self,u,H,arm,b):
  cd=self.cards[u];pr=self.score(u,H,arm=='book');g=pr['g']
  vals=pr['mu'].copy() if arm=='likely' else (g[:,0].copy() if H or b==7 or arm=='myopic' else np.maximum(g[:,0],g[:,1:].max(1)/2))
  side=cd['bside'] if arm=='repeat' else int(np.argmax(vals))
  return float(vals[side]),side,pr
 def grant(self,arm,b,slot,shadow=False):
  hist=self.hist[arm];pool=[u for u,c in self.cards.items() if c['birth']<b and len(hist[u])<2 and (not hist[u] or hist[u][-1]['block']!=b)]
  role='book' if shadow else arm
  if role in ('balanced','repeat','uniform'):
   if role!='uniform':
    d=min(len(hist[u]) for u in pool);pool=[u for u in pool if len(hist[u])==d]
   rr=np.random.default_rng(self.seed+227731*b+1823*slot);u=pool[int(rr.integers(len(pool)))];val,side,pr=self.value(u,hist[u],role,b)
  else:
   vals=[self.value(u,hist[u],role,b) for u in pool];ix=int(np.argmax([t[0] for t in vals]));u=pool[ix];val,side,pr=vals[ix]
  return dict(uid=u,side=int(side),depth=len(hist[u]),value=val,g=pr['g'][side].tolist(),mu=float(pr['mu'][side]),change=float(pr['change'][side,0]),pred=pr['obs'][side].tolist(),future=pr['future'][side].tolist())
 def choice(self,arm,u):
  h=self.hist[arm][u];return h[-1]['new'] if h else -1
 def pay(self,arm,b,slot,u,j,y):
  h=self.hist[arm][u];prev=self.choice(arm,u);ret=keep(self.cards[u]['stats'],[x['side'] for x in h]+[j],[x['y'] for x in h]+[y],prev)
  h.append(dict(block=b,slot=slot,side=int(j),y=list(y),old=prev,new=ret));return ret
 def allowance(self,b):return sum(c['birth']<b for c in self.cards.values())//2

