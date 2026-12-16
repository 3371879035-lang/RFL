"""NumPy inference. All search, centering, ablations and legal actions are fixed before a receipt exists."""
import numpy as np
SIG=np.array([0,1,2,2,2,2,3,4]);DU8=SIG-2
def ff(x,w):
 h=np.tanh(((x-w['mx'])/w['sx'])@w['W0']+w['b0']);return h@w['W1']+w['b1']
def propensity(x,p0,weights):
 ps=[]
 for w in weights:
  z=ff(x,w).reshape(2,2,8)+np.log(np.maximum(p0,1e-30));z=np.where(p0>0,z,-1e20);e=np.exp(z-z.max((1,2),keepdims=True));ps.append(e/e.sum((1,2),keepdims=True))
 return np.mean(ps,axis=0)
def idx(mode):
 return np.arange(16) if mode=='full' else np.tile(np.arange(8) if mode=='typed' else SIG,2)
def project(y,p,mode):
 ix=idx(mode);H=np.eye(ix.max()+1)[ix];R=p.reshape(2,16);den=R@H;u=np.einsum('qra,qr,rd->qda',y.reshape(2,16,2),R,H)
 mu=(u/np.maximum(den[...,None],1e-30))[:,ix];return mu.reshape(2,2,8,2)
def after(x,p,hist,sg,m,w,mode):
 ix=idx(mode);dim=ix.max()+1;f=ff(x,w).reshape(2,dim*2+4);d=f[:,:dim*2].reshape(2,dim,2)[:,ix].reshape(2,2,8,2);hs=hist if mode=='full' else project(hist,p,mode)
 g=d+sg[:,None]+f[:,-4:-2][:,None,None,:]*hs+f[:,-2:][:,None,None,:]*DU8[None,None,:,None]
 return m+g-(p[...,None]*g).sum((1,2),keepdims=True)
def routes(y,base):
 ok=np.eye(2,dtype=bool)
 if base>=0:ok[:,base]=True
 return np.concatenate((np.zeros(y.shape[:-1]+(1,)),np.where(ok[:,None,None,:],y,-np.inf)),axis=-1).argmax(-1)-1
