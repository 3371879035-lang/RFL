from public434 import *
def soft(x):
 return normexp(np.asarray(x,dtype='f8'))
def lp(x):return np.log(np.maximum(x,1.e-300))
def act(v):
 return np.argmax(np.stack((np.zeros(v.shape[:-1]),v[...,0]-v[...,1],v[...,2]-v[...,3]),axis=-1),-1)
class Member:
 def __init__(self,p):
  with np.load(p) as z:self.p=dict(z)
  self.T=soft(self.p['T']);self.H=soft(self.p['H']);self.K=len(self.T)
 def heads(self,x,s):
  d=self.p;linear=lambda a,n:a@d[n]+d[n+'b'];ss=np.tanh(linear(s,'s0'));e=np.r_[(x-d['mu'])/d['sd'],ss.mean(0)];pi=soft(linear(np.tanh(linear(e,'x0')),'x1'));L=soft(linear(ss,'ly').reshape(len(ss),self.K,NY));M=soft(linear(ss,'lm').reshape(len(ss),self.K,1,16)+d['ym'][None]);return pi,L[:,:,:,None]*M
class Ensemble:
 def __init__(self,paths):
  self.members=[Member(p) for p in paths];self.H=np.concatenate([m.H for m in self.members]);self.T=np.concatenate([m.T for m in self.members]);self.V=self.T@VEC
 def law(self,x,s):
  heads=[m.heads(np.array(x,'f4'),np.asarray(s,'f2').astype('f4')) for m in self.members];return np.concatenate([p[0]/len(heads) for p in heads]),np.concatenate([p[1] for p in heads],1)
 def ticket(self,x,s,uniform):
  w,L=self.law(x,s);nh=w@self.H.reshape(len(w),-1);nh=nh.reshape(4,3);V=w@self.V;N=len(s)
  # J[d,l,h,z] is the pretest joint probability; z=(two terminal components per arm, joint process witness).
  J=np.einsum('k,klh,dkz->dlhz',w,self.H,L.reshape(N,len(w),-1),optimize=True);pz=J.sum(2)[:,0,:];information=(J*(lp(J)-lp(nh)[None,:,:,None]-lp(pz)[:,None,None,:])).sum((2,3))
  dstar,int_axis=np.unravel_index(int(information.argmax()),information.shape);views={}
  for name,di in [('chosen',dstar),('uniform',uniform)]:
   di=int(di);ax=int(information[di].argmax());ll=L[di];mix=w[:,None,None]*ll;tot=mix.sum(0);post=mix/tot[None];wy=mix.sum(2);wy=wy/wy.sum(0,keepdims=True)
   v=np.einsum('kym,kv->ymv',post,self.V,optimize=True);vy=wy.T@self.V;H=np.einsum('kym,klh->ymlh',post,self.H,optimize=True);hy=np.einsum('ky,klh->ylh',wy,self.H,optimize=True)
   # Stated conditional predictions for the chosen program/axis: local process and terminal sign, not a truth label.
   hk=J[di,ax].reshape(3,NY,16)/nh[ax,:,None,None];arm=ax//2;mindex=np.arange(16)//4 if arm==0 else np.arange(16)%4;yp=1+np.sign(VEC[:,ax]);pm=hk.sum(1)@np.eye(4)[mindex];py=hk.sum(2)@np.eye(3)[yp]
   pub=dict(d=di,axis=ax,info=float(information[di,ax]),forecast_process=pm.tolist(),forecast_terminal=py.tolist(),pre_prob_process=(nh[ax]@pm).tolist(),pre_prob_terminal=(nh[ax]@py).tolist(),acts=act(v).tolist(),terminal_acts=act(vy).tolist(),p_y=tot.sum(1).tolist())
   views[name]=(pub,(v,H,vy,hy))
  ticket=dict(prior=nh.tolist(),prior_v=V.tolist(),prior_act=int(act(V)),info_matrix=information.tolist(),views={n:v[0] for n,v in views.items()})
  return ticket,{n:v[1] for n,v in views.items()}
def realize(ticket,look,receipt,name):
 p=ticket['views'][name];y,m=map(int,receipt);v,h,vy,hy=look[name];return dict(act=p['acts'][y][m],v=v[y,m].tolist(),h=h[y,m].tolist(),term_act=p['terminal_acts'][y],term_v=vy[y].tolist(),term_h=hy[y].tolist())
