from workflow396 import *
def restore_condition(q):
 m=object.__new__(Condition);m.mu=q['mu'];m.sd=q['sd'];m.net=Encoder(len(m.mu));m.net.load_state_dict(q['n']);m.net.eval();m.rules=q['rules'];m.w=q['w'].copy();m.sham=m.w.copy();m.fresh=m.w.copy();m.generation=q['gen'];return m
NUTIL=np.array([[uof(z//16,z//4%4,g) for z in range(64)] for g in range(4)],np.float32)
def weights_after(w,p):
 x=np.log(np.maximum(w,1e-230))+np.log(np.maximum(p,1e-18));x-=x.max();q=np.exp(x);return q/q.sum()
def orientation(P,f1,f2):
 if f1==f2:return np.ones(P.shape[1])*.5
 a=P[0,:,f1]*P[1,:,f2];b=P[0,:,f2]*P[1,:,f1];return np.divide(a,a+b,out=np.full_like(a,.5),where=a+b>1e-24)
def cells(net,X):
 z=(X-net.mu)/net.sd;K=net.K;n=len(z)
 with torch.no_grad():
  pi=(net.pnet(torch.tensor(z))/net.temp).softmax(-1).numpy();cmd=np.broadcast_to(np.eye(4,dtype=np.float32),(n,K,4,4));cd=np.broadcast_to(np.eye(K,dtype=np.float32)[None,:,None],(n,K,4,K));xx=np.broadcast_to(z[:,None,None],(n,K,4,z.shape[1]));pa=net.mods['process'](torch.tensor(np.concatenate((xx,cd,cmd),3)))[...,:64].softmax(-1).numpy()
 return pi,pa
class Think:
 def __init__(self,i,k,C):
  w=C['sample_from_A'];d=HERE/'run1'/str(i);st=torch.load(d/f"condition_{w['generation']:04}.pt",map_location='cpu',weights_only=False);self.m=restore_condition(st[k+'/'+w['role']]);pa=arr(d/f"{w['weight_wave']:03}_practice"/(k+'_issued.npz'));self.m.w=pa[w['role']+'_w'].copy();self.pr=getprior(i,k)
  # Medoids are actual training receipts. No invented fractional actuator or natural action.
  ar=arr(HERE/'background2'/(str(i)+k+'.npz'));o=ar['o'];q=self.pr.encode(o);X=(o-self.pr.ou)/self.pr.os;med=[]
  for a,ce in enumerate(self.pr.centres):
   ids=np.flatnonzero(q==a);assert len(ids)>0;med.append(o[ids[((X[ids]-ce)**2).sum(1).argmin()]])
  self.med=np.stack(med)
 def forecast(self,z,u0):
  n=len(z['g']);N=self.pr.K;g=z['g'];fo={t:[] for t in ('f','d','r','base','side','p')};late=self.med[:,7:11].argmax(1)
  for u in range(4):
   X=np.stack([data4(x,u) for x in z['x']]);pi,p=cells(self.pr,X);P=p@SG;num=(p*GAIN[g,None,None,:])@SG;q=self.m.parts(np.repeat(X,N,0),np.tile(self.med,(n,1)),P.reshape(n*N,4,9),num.reshape(n*N,4,9),np.tile(late,n));f=q['p'].reshape(n,N,4,M,9);v=q['v'].reshape(n,N,4,M);ctxside=q['side'].reshape(n,N,4);cap=(p[:,np.arange(N),late]*NUTIL[g,None,:]).sum(2);fo['f'].append(np.einsum('nc,ncams->nams',pi,f,optimize=True));fo['d'].append(np.einsum('nc,ncam->nam',pi,v,optimize=True));fo['r'].append(v);fo['p'].append(pi);fo['base'].append((pi*cap).sum(1));fo['side'].append(np.einsum('nc,nca->na',pi,ctxside))
  return {t:np.stack(v,1) for t,v in fo.items()}
 def current(self,z,h,u,s):
  if s.o5 is None:return None
  return (data4(z['x'][h],u),observed(s.o4,s.o5,s.did[4]),int(z['g'][h]),s.o5[9])
 def actual(self,rr):
  X=np.stack([z[0] for z in rr]);o=np.stack([z[1] for z in rr]);g=np.array([z[2] for z in rr]);nom=np.array([z[3] for z in rr]);ps,nu,_,_=base(self.pr,X,o,g);Q=self.m.parts(X,o,ps,nu,nom);Q['prior']=nu.sum(2);return Q
def phi(z,fo):
 # Natural-effect errors antisymmetric by construction: same command has identically zero correction.
 x=z['x'];v=np.c_[np.ones(len(x)),x[:,26:33],x[:,-5:]];v=v/(np.r_[1,np.ones(7)*5,np.ones(5)*1.5]);X=np.eye(4)[None,:,:,None]*v[:,None,None,:];return X.reshape(len(x),4,-1)
class Binder:
 def __init__(self,th):
  self.init=th.m.w.copy();self.w=self.init.copy();self.reverse=self.w.copy();self.X=[];self.Y=[];self.co=None
 def learn(self,probe,real,obs,features,base_diff):
  a=probe['a'];f1,f2=obs;P=np.stack(real);o=orientation(P,f1,f2);pre=self.w[a].copy();self.w[a]=weights_after(pre,o);self.reverse[a]=weights_after(self.reverse[a],orientation(P,f2,f1));self.X.append(np.asarray(features));self.Y.append(float(probe['true_kappa']-base_diff));return pre,self.w[a].copy(),o
 def consolidate(self):
  if self.X:
   x=np.stack(self.X);y=np.asarray(self.Y);self.co=np.linalg.solve(x.T@x+12*np.eye(x.shape[1]),x.T@y)
 def choices(self,z,u,fo,fm,mode):
  w=self.init if mode=='no_new' else self.reverse if mode=='wrong' else self.w
  value=np.einsum('nucam,am->nuca',fo['r'],w,optimize=True).max(3);tail=(value*fo['p']).sum(2);cost=fo['base']+(fm@self.co if self.co is not None and mode not in ('no_new','unlearned_cost') else 0);vs=tail if mode=='ignore_early_cost' else tail+cost;vs=np.where(z['legal'],vs,-1e10);early=vs.argmax(1);idx=np.arange(len(u));early=np.where(vs[idx,u]>=vs[idx,early],u,early)
  if mode=='fixed_early':early=u.copy()
  return early,w
def all_tests(H,w,u0,leg,h):
 # Conditional mutual information about which action-path generated each fact. No reward for making two endpoints differ.
 sc=[];u=int(u0[h])
 for v in np.flatnonzero(leg[h]):
  if v==u:continue
  for a in range(4):
   p=H['f'][h,u,a];q=H['f'][h,v,a];joint=p[:,:,None]*q[:,None,:];flip=joint.transpose(0,2,1);real=joint+flip;o=np.divide(joint,real,out=np.ones_like(joint)*.5,where=real>1e-20);bar=np.einsum('m,mij->ij',w[a],joint);bp=np.divide(bar,bar+bar.T,out=np.ones_like(bar)*.5,where=bar+bar.T>1e-20);info=float((w[a][:,None,None]*joint*np.log(np.maximum(o,1e-20)/np.maximum(bp,1e-20))).sum());sc.append((info,int(v),a))
 return sc

