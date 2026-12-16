from learner392 import *
FN=('own','request','execution','both')
def Tlong(x):return torch.tensor(x,dtype=torch.long)
class FactNet(nn.Module):
 def __init__(self,d=98,w=64):
  super().__init__();self.body=nn.Sequential(nn.Linear(d,w),nn.Tanh(),nn.Linear(w,w),nn.SiLU());self.h=nn.ModuleList([nn.Linear(w,out) for out in (4,4*4*4,4*4*4,4*4*4,4*4*4*4)])
 def forward(self,x):
  x=self.body(x);n=len(x);b,e,za,ze,zae=[h(x) for h in self.h];return b,e.view(n,4,4,4),za.view(n,4,4,4),ze.view(n,4,4,4),zae.view(n,4,4,4,4)
def pref(s,orig):
 q=np.argmax(s,axis=-1);return np.where(s[np.arange(len(s)),orig]==s.max(1),orig,q)
def one_tree(x,y,leaf=14):return Tree.fit(x,y,y,np.zeros(y.shape[1]),dict(parent_mass=8,leaf_floor=leaf))
class FActor:
 def __init__(self,z):
  self.mu=z['mu'];self.sd=z['sd'];self.net=FactNet(len(self.mu));self.net.load_state_dict(z['weights']);self.late=Tree(z['late']);self.early=Tree(z['early'])
 def state(self):return dict(mu=self.mu,sd=self.sd,weights=self.net.state_dict(),late=self.late.nodes,early=self.early.nodes)
 def early_choice(self,pre0,u):
  xx=np.c_[pre0,u];v,l=self.early.predict(xx);s=v.argmax(1);return s,np.where(s==2,1-u,u),l
 def predict(self,x,g,orig):
  with torch.no_grad():
   pb,pe,qa,qe,qae=[v.softmax(-1).numpy() for v in self.net(ten((x-self.mu)/self.sd))]
  # pe[x,b,a,e], qe[x,b,e,z], qae[x,b,a,e,z]. Both unknown B and E are marginalized.
  q=np.stack((qa,np.einsum('nbae,nbez->nbaz',pe,qe),np.einsum('nbae,nbaez->nbaz',pe,qae)),1)
  joint=(pb[:,None,:,None,None]*q).transpose(0,1,3,2,4);U=yscore(np.arange(4)[:,None],np.arange(4)[None,:],g[:,None,None]);v=np.einsum('nmabz,nbz->nma',joint,U);cmd=np.stack([orig]+[pref(v[:,j],orig) for j in range(3)],1);gx=np.c_[x,v.reshape(len(x),-1)];gv,leaf=self.late.predict(gx);who=gv.argmax(1);late=cmd[np.arange(len(x)),who]
  return dict(pb=pb,pe=pe,pje=np.einsum('nb,nbae->nae',pb,pe),qa=qa,qe=qe,qae=qae,joint=joint,v=v,cmd=cmd,lx=gx,choice=who,late=late,leaf=leaf)
def train(z,seed,steps):
 x=z['x'];u=z['u'];n=len(u);fold=(hashcode(z['ids'],3928553)%10).astype(int);assert len(np.unique(z['ids']))==len(u);fit=np.flatnonzero(fold<6);jury=np.flatnonzero((fold==6)|(fold==7));early=np.flatnonzero(fold>=8);assert np.all(z['reach'])
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=FactNet(x.shape[-1]);mu=x[fit].mean((0,1));sd=np.sqrt(x[fit].var((0,1))+.05);xx=ten((x-mu)/sd);b=Tlong(z['B']);e=Tlong(z['exe']);bb=Tlong(z['bits']);opt=torch.optim.AdamW(m.parameters(),lr=.0018,weight_decay=.002);losslog=[]
 for j in range(steps):
  h=rng.choice(fit,64);B=b[h].repeat_interleave(2);ev=e[h].reshape(-1,4);bz=bb[h].reshape(-1,4);x0=xx[h].flatten(0,1);num=len(x0);ps,pe,qa,qe,qq=m(x0);ix=torch.arange(num);ss=ix[:,None];a=torch.arange(4)[None,:].expand(num,-1);g0=B[:,None].expand_as(a)
  ce=nn.functional.cross_entropy;loss=ce(ps,B)+ce(pe[ix,B].reshape(-1,4),ev.reshape(-1))+ce(qa[ix,B].reshape(-1,4),bz.reshape(-1))+ce(qe[ss,g0,ev].reshape(-1,4),bz.reshape(-1))+ce(qq[ss,g0,a,ev].reshape(-1,4),bz.reshape(-1));opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if j%75==0 or j==steps-1:losslog.append([j+1,float(loss.detach())])
 actor=FActor(dict(mu=mu,sd=sd,weights=m.state_dict(),late=Tree.zero(np.zeros(len(FN))).nodes,early=Tree.zero(np.zeros(3)).nodes));Y=yscore(z['B'][:,None,None],z['bits'],z['g'][:,None,None]);n0=len(jury);pr=actor.predict(x[jury].reshape(2*n0,-1),z['g'][jury].repeat(2),z['inc'][jury].reshape(-1));yy=Y[jury].reshape(-1,4);cmd=pr['cmd'];vals=np.take_along_axis(yy,cmd,axis=1);actor.late=one_tree(pr['lx'],vals-vals[:,:1])
 n0=len(early);pr=actor.predict(x[early].reshape(2*n0,-1),z['g'][early].repeat(2),z['inc'][early].reshape(-1));cc=pr['late'].reshape(-1,2);yn=Y[early];ix=np.arange(n0);nslot=u[early];inc=z['inc'][early];val=np.c_[yn[ix,nslot,inc[ix,nslot]],yn[ix,nslot,cc[ix,nslot]],yn[ix,1-nslot,cc[ix,1-nslot]]];actor.early=one_tree(np.c_[x[early,0,:len(PRE_NAMES)],nslot],val-val[:,:1],leaf=18)
 return actor,dict(fit=len(fit),jury=len(jury),early=len(early),n=n,steps=steps,loss=losslog)
