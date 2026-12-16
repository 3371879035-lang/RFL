import ensemble527
from core527 import *
from consistency import weights as trust
from panelC import memgrade
from panelB import score as ordinary_score
modes=('00','10','01','11')
class Consistent(State):
 def refresh(self):
  if getattr(self,'position',-1)!=len(self.M):
   self.position=len(self.M)
   self.evidence,self.counts=trust(history(self.M,self.j),self.name.startswith(('d','base_d')) or self.ab=='masked')
 def stats(self,q):
  if self.mode[1]=='0':return super().stats(q)
  self.refresh()
  n,w=self.use.get(q,(0,0))
  p,h=self.counts.get(tuple(np.asarray(code(q),'f').tolist()),(0.,0.))
  return (n+p)/6,(w+h)/max(1,n+p)
 def estimate(self,Q,h):
  self.refresh()
  w=load(self.name);x=self.query(Q,h);m=self.evidence if self.mode[0]=='1' else history(self.M,self.j)
  if self.name.startswith(('d','base_d')):m,x=brief(m,x)
  out=head(w,m,x)
  if self.ab=='masked':
   b=m.copy();b[:,42:CUT]=0;x[:,BASE:]=0;alt=head(w,b,x)
   for k,q in enumerate(Q):
    if q not in self.use:out[k]=alt[k]
  return out
def run(r,j,z,M,q,method,arm='r',ab='full'):
 s=(Consistent if method in modes[1:] else State)(j,[] if method=='clear' else M,arm,ab)
 s.mode=method; s.plan=q
 while s.left:
  if s.log:action,pay=s.choose()
  else:action,pay=q,False
  assert not pay
  act((r,j,z),s,action,pay,len(s.log)+1)
 return dict(plan=s.plan,log=s.log,loss=s.loss,nmem=len(s.M)),s.M
def memory(r):
 z,_,alt=native.schedule(r,'pair')
 src,M0=run(r,0,z,[],(),'00');old=src['plan']
 d=dict(r=r,z=z,alt=alt,src=src,old=old)
 for key in [*modes,'clear']:
  M=M0;d[key]=[]
  for j in range(1,6):
   row,M=run(r,j,z,M,old,key)
   d[key].append(row)
  if key!='clear':d[key+'_fork']=run(r,1,alt,M0,old,key)[0]
 return d
def view(d,k):
 return dict(**{a:d[a] for a in ['r','z','alt','src','old']},paths=[d[k],d['clear']],fork=d[k+'_fork'])
def memscore(d):return {k:memgrade(view(d,k)) for k in modes}
arms=[(k,'r','full') for k in [*modes,'clear']]+[('00','s','full')]
def series(r):
 out=[]
 plan=native.schedule(r,'flow',8,.225 if r%2==0 else .4)
 for key,arm,ab in arms:
  M=[];blocks=[]
  for j,z in enumerate(plan):
   row,M=run(r,j,z,M,(),key,arm,ab)
   blocks.append(row)
  out.append(dict(r=r,blocks=blocks,method=key,name=arm,ab=ab))
 return out
def flowgrade(group):
 r=group[0]['r'];y=np.zeros((len(group),8,16),np.int8)
 laws=native.schedule(r,'flow',8,.225 if r%2==0 else .4)
 for j,z in enumerate(laws):
  for t in range(16):
   sp=task(r,j,901+t,z)
   cache={}
   for i,col in enumerate(group):
    q=col['blocks'][j]['plan']
    if q not in cache:cache[q]=play(sp,q)['bit']
    y[i,j,t]=cache[q]
 return y,laws
