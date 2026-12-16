"""Learner: no environment imports; labels are actual bought slates. No look at alternate t4 when acting."""
from common392 import *
import torch,copy
from torch import nn
def ten(x):return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
def take(z,ix):return {k:v[ix] for k,v in z.items()}
def join(rows):return {k:np.concatenate([v[k] for v in rows]) for k in rows[0]}
def trim(z,limit,rng):
 n=len(z['x']);return take(z,np.sort(rng.choice(n,limit,replace=False))) if n>limit else z
def prefer(p,orig):
 action=np.argmax(p,axis=-1);ix=np.arange(len(p));return np.where(p[ix,orig]==p[ix,action],orig,action)
class Heads(nn.Module):
 def __init__(self,d,h):
  super().__init__();self.mods=nn.ModuleList(nn.Sequential(nn.Linear(d,h),nn.Tanh(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,4)) for _ in range(3))
 def forward(self,x):
  a=torch.stack([m(x) for m in self.mods],1);return a-a.mean(-1,keepdim=True)
class Actor:
 def forward(self,x,orig):
  with torch.no_grad():p=self.net(ten((x-self.mu)/self.scale)).numpy()
  f,h,n=p[:,0],p[:,1],p[:,2];tree,leaf=self.scope.predict(x);S=np.stack([f,f+self.avg,f+tree,f+h,n],1);cmd=np.stack([orig]+[prefer(s,orig) for s in S.transpose(1,0,2)],1);gx=np.c_[x,S.reshape(len(x),-1)];w,jnode=self.judge.predict(gx);selected=w.argmax(1);action=cmd[np.arange(len(x)),selected];return dict(pred=S,cmd=cmd,action=action,which=selected,jnode=jnode,snode=leaf,jx=gx)
 def pack(self):
  return dict(net={k:x.detach().clone() for k,x in self.net.state_dict().items()},mu=self.mu,scale=self.scale,avg=self.avg.copy(),scope=copy.deepcopy(self.scope.nodes),judge=copy.deepcopy(self.judge.nodes),width=self.width)
 @classmethod
 def unpack(cls,z):
  obj=cls();obj.width=z['width'];obj.net=Heads(len(z['mu']),obj.width);obj.net.load_state_dict(z['net']);obj.mu=z['mu'];obj.scale=z['scale'];obj.avg=z['avg'];obj.scope=Tree(z['scope']);obj.judge=Tree(z['judge']);return obj
class Learner(Actor):
 def __init__(self,c,archive,seed):
  self.c=c;self.width=c['width'];torch.manual_seed(seed);self.rng=np.random.default_rng(seed);roots=archive['ids'];good=archive['ok'];jury=(hashcode(roots,392497)%5)==0
  data={k:archive[k] for k in ('ids','x','orig','sn','sf','paired')};self.old=take(data,good&~jury);assert len(set(self.old['ids'])&set(roots[jury]))==0
  self.fresh=[];self.juries=[];x=self.old['x'];self.mu=x.mean(0);self.scale=np.sqrt(x.var(0)+0.05);self.net=Heads(x.shape[1],self.width);self.opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=0.002);self.judge=Tree.zero(np.zeros(len(EX)));self.steps=0;self.fits=0
  self.fit(c['warm_steps']);self.induce();j=take(data,good&jury);self.jury(j['x'],j['orig'],j['sn'],self.forward(j['x'],j['orig']));self.judge_now()
 def fit(self,steps):
  fresh=join(self.fresh) if self.fresh else None;bs=self.c['batch']
  for t in range(steps):
   m=bs//2 if fresh is not None else 0
   datasets=[take(self.old,self.rng.integers(len(self.old['x']),size=bs-m))]
   if m:datasets.append(take(fresh,self.rng.integers(len(fresh['x']),size=m)))
   q=join(datasets);p=self.net(ten((q['x']-self.mu)/self.scale));vn=ten(cent(q['sn']));vf=ten(cent(q['sf']));mask=torch.from_numpy(q['paired'].astype(bool));f,h,n=p[:,0],p[:,1],p[:,2];tg=torch.where(mask[:,None],vn-vf,vn-f.detach());loss=(n-vn).square().mean()+(h-tg).square().mean()
   if mask.any():loss=loss+(f[mask]-vf[mask]).square().mean()
   self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();self.steps+=1
 def induce(self):
  fresh=join(self.fresh) if self.fresh else None;rd=self.rng;cap=self.c['tree_cap'];old=take(self.old,self.old['paired']);ps=[trim(old,cap,rd)] if fresh is None or not np.any(fresh['paired']) else [trim(old,cap//2,rd),trim(take(fresh,fresh['paired']),cap//2,rd)];q=join(ps);j=cent(q['sn'])-cent(q['sf']);self.avg=j.mean(0);self.scope=Tree.fit(q['x'],j,j,np.zeros(4),dict(parent_mass=6,leaf_floor=10));self.fits+=1
 def jury(self,x,orig,y,fc):
  uu=np.take_along_axis(y,fc['cmd'],axis=1);dv=uu-y[np.arange(len(y)),orig,None];self.juries.append(dict(x=fc['jx'],y=dv))
 def judge_now(self):
  # Fresh chronological jury results are not also fitted by gradient descent.
  cap=self.c['jury_cap'];base=trim(self.juries[0],cap if len(self.juries)==1 else cap//2,self.rng)
  q=base if len(self.juries)==1 else join([base,trim(join(self.juries[1:]),cap//2,self.rng)]);self.judge=Tree.fit(q['x'],q['y'],q['y'],np.zeros(len(EX)),dict(parent_mass=8,leaf_floor=16))
def slicing(fc,ix):return {k:v[ix] for k,v in fc.items()}
def top_questions(m,x,orig,fc,seed,mode):
 # Choose executable pairs and the contextual explanation before observing their outcomes.
 rng=np.random.default_rng(seed);n=len(x);rank=rng.permutation(n);route=[]
 for v in x:
  j=0;z={}
  while 'field' in m.scope.nodes[j]:
   h=m.scope.nodes[j];side=int(v[h['field']]>h['cut']);z[j]=side;j=h['right' if side else 'left']
  route.append(z)
 cache={};pairs=[(i,j) for i in range(4) for j in range(i+1,4)];rv=rng.random((n,n));ps=fc['pred'];cmd=fc['cmd']
 def card(i,j):
  if (i,j) in cache:return cache[i,j]
  sep=next((v for v,b in route[i].items() if v in route[j] and b!=route[j][v]),-1)
  h=m.scope.nodes[sep] if sep>=0 else None
  if h is not None and route[i][sep]:i,j=j,i
  if h is None:L=R=m.avg;field=-1;cut=None
  else:L=np.asarray(m.scope.nodes[h['left']]['value']);R=np.asarray(m.scope.nodes[h['right']]['value']);field=h['field'];cut=h['cut']
  dif=L-R;dist=float(np.minimum(np.abs((x[i]-x[j])/m.scale),2).mean());best=None
  for a,b in pairs:
   vl,vr=float(L[a]-L[b]),float(R[a]-R[b]);di=ps[i,:,a]-ps[i,:,b];dj=ps[j,:,a]-ps[j,:,b];span=float(max(np.ptp(di),np.ptp(dj)));relevant=int(np.any(cmd[[i,j]]==a) and np.any(cmd[[i,j]]==b));reversal=int(vl*vr<0);strength=abs(float(dif[a]-dif[b]))
   # Model-generated action order interaction, committee disagreement, support in near public contexts.
   val=(strength+span)*(1+relevant)*(1+reversal)/(1+dist)
   if best is None or val>best[0]:best=(val,a,b,vl,vr,span,relevant)
  score,a,b,vl,vr,span,relevant=best;out=dict(h=[int(i),int(j)],field=field,node=sep,cut=cut,actions=[a,b],interaction=[vl,vr],span=span,action_relevant=relevant,rank=float(score),near=dist);cache[i,j]=out;cache[j,i]=out;return out
 if mode=='ordinary':return [dict(h=[int(i)]) for i in rank]
 pool=list(map(int,rank));out=[]
 while len(pool)>=2:
  if mode=='paired' or len(out)%4==0:q=card(pool[0],pool[1])
  else:
   # For each anchor include its randomized peers on both sides; computing only true split crossings is sufficient when available.
   cand=[card(pool[l],pool[j]) for l in range(len(pool)) for j in range(l+1,len(pool))]
   q=max(cand,key=lambda p:(p['node']>=0,p['rank'],rv[p['h'][0],p['h'][1]]))
  out.append(q);pool.remove(q['h'][0]);pool.remove(q['h'][1])
 return out
