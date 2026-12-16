"""NumPy only. No simulator, true hypothesis or external judge at decision time."""
import numpy as np
def sm(x):
 v=np.exp(x-x.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def affinity(outputs):
 shape=outputs.shape;v=outputs.reshape(*shape[:-1],4,34);F=sm(v[...,:3]);S=sm(v[...,3:27].reshape(*v.shape[:-1],8,3));N=sm(v[...,27:32]);pct=np.broadcast_to(F[...,None,:2],(*F.shape[:-1],8,2));loc=np.concatenate((pct,F[...,None,2:3]*S),-1);return np.concatenate((loc,N[...,None,:]),-2),4*np.tanh(v[...,32:34]/4)
class ProbeNet:
 def __init__(self,path):
  with np.load(path,allow_pickle=False) as z:self.w={s:z[s] for s in z.files}
 def distributions(self,root,probes):
  w=self.w;lin=lambda x,n:x@w[n+'w']+w[n+'b'];rh=np.tanh(lin((np.asarray(root,'float32')-w['rm'])/w['rs'],'r'));rr=np.tanh(lin(rh,'rh'));pi=sm(lin(rr,'prior'))
  xx=np.tanh(lin((np.asarray(probes,'float32')-w['xm'])/w['xs'],'p'));g=np.tanh(lin(np.concatenate((np.broadcast_to(rr,(len(xx),len(rr))),xx,rr*xx),-1),'f'));b=lin(g,'shared');c=lin(g,'delta').reshape(-1,4,34)+b[:,None,:];L,V=affinity(c.reshape(len(g),-1))
  return pi,L,V
def plan(pi,L,V,probes,mode='local',rand_slot=None):
 # P x feature x observable x confirmation side. One visible fact, not eight copies of the same receipt.
 joint=np.einsum('h,phko,phj->pkoj',pi.astype('float64'),L.astype('float64'),V.astype('float64'));prob=np.einsum('h,phko->pko',pi,L)
 prev=(pi[None,:,None]*V).sum(1);pre=prev.argmax(-1);route=joint.argmax(-1);after=joint.max(-1).sum(-1);G=after-prev.max(-1)[:,None]
 chans=list(range(8)) if mode!='terminal' else [8];pp=range(len(probes)) if rand_slot is None else [rand_slot]
 a,k=max(((a,k) for a in pp for k in chans),key=lambda t:(float(G[t]),float(after[t]),-t[0],-t[1]))
 return dict(probe=int(probes[a]),pi=pi.tolist(),L=L[a,:,k].tolist(),V=V[a].tolist(),mass=prob[a,k].tolist(),pre=int(pre[a]),route=route[a,k].tolist(),channel=int(k),gain=float(G[a,k]),expected=float(after[a,k]))
def posterior(p,o):
 h=np.asarray(p['pi'])*np.asarray(p['L'])[:,o];return (h/h.sum()).tolist()
def decide(stats,inc,probe_side,diagnostic,j,confirmed):
 # Only confirmed j or an actual old incumbent may persist. Sample counts are genuine, and each receipt appears once.
 c=np.array(stats,dtype=int,copy=True)
 if probe_side in (0,1):c[probe_side]+=[1,int(diagnostic)]
 c[j]+=[1,int(confirmed)];old=0 if inc else -1;K=old if inc and c[0,1]>0 else -1
 if c[j,1]>0 and (K<0 or c[j,1]*c[K,0]>c[K,1]*c[j,0]):K=j
 return int(K)

