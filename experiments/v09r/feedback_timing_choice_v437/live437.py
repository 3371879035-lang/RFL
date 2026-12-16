"""Step the two real controllers up to a requested time. No terminal result is read by this interface."""
from world437 import e,ED,birth,reading
class Path:
 def __init__(self,case,tape,mask):
  self.j=case;self.rules=case.rules;self.mask=mask;self.st=case.ep.enact(case.slot);self.requests={};self.public={};E=case.E;h=case.h
  first=self.edit(4,int(self.st.early));self.s=e.old.Session(E.world(E.start(h),tape),E.z,h,first)
  for k in range(min(4,len(self.s.sub))):self.public[k]=list(map(int,E.z['O'][h,k].tolist()))
  if self.s.o4 is not None:self.public[4]=list(map(int,self.s.o4))
 def edit(self,tm,req):
  self.requests[tm]=int(req)
  for j,(t,a,b) in enumerate(self.rules):
   if t==tm and self.mask&(1<<j) and req==a:return int(b)
  return int(req)
 def go(self,tm):
  while self.s.e.live and len(self.s.sub)<tm:
   j=len(self.s.sub);obs=list(map(int,self.s.ob()));self.public[j]=obs
   q=int(self.st.next(j,obs,self.s.sub,self.s.did,self.s.o4[:9]));self.s.send(j,self.edit(j,q),obs)
  if self.s.e.live:self.public[len(self.s.sub)]=list(map(int,self.s.ob()))
 def proof(self):
  return dict(mask=self.mask,obs=self.public,sub=list(map(int,self.s.sub)),did=list(map(int,self.s.did)),before=self.requests,live=bool(self.s.e.live))
def pair(j,tape,d):
 a,b=ED[d];t,fr,to=j.rules[d//2];l=Path(j,tape,a);h=Path(j,tape,b);l.go(t+1);h.go(t+1)
 get=lambda v,ix:v[ix] if ix<len(v) else None
 m=birth(get(l.s.sub,t),fr,get(l.s.did,t),get(h.s.did,t),l.public.get(t+1),h.public.get(t+1))
 return l,h,m,len(l.s.sub)+len(h.s.sub)
def later(l,h,t,lag):
 l.go(t+lag);h.go(t+lag);return reading(h.public.get(t),l.public.get(t+lag),h.public.get(t+lag)),len(l.s.sub)+len(h.s.sub)

