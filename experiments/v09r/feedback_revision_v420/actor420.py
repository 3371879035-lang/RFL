"""NumPy-only conditional reader. Features precede the paid receipt. Native sides are 0,1; -1 means original."""
import numpy as np
from actor418 import DU,soft
from pair419 import context
VAL=np.arange(-2.,3.);FOLD=np.eye(5)[DU.astype(int)+2];SIG=np.arange(8)
def inputs(ctx,inc,s,o,j):
 x,pr,L=ctx;n=len(x);I=np.arange(n)
 inc,s,o,j=[np.broadcast_to(v,(n,)).astype(int) for v in (inc,s,o,j)];order=np.stack((j,1-j),1)
 q=pr*L[I,:,s,o];q/=q.sum(1,keepdims=True);Fy=L@FOLD;Q=L[I,:,j,:];native=np.einsum('nz,nzo,nzay->noay',q,Q,Fy,optimize=True);m=native[:,:,0].sum(-1);c=native/m[:,:,None,None];c=np.take_along_axis(c,order[:,None,:,None],axis=2);prior=np.einsum('no,noay->nay',m,c);v=c@VAL;xx=x[:,48:144].reshape(n,2,48)
 X=np.column_stack((x[:,:48],xx[I,j],xx[I,1-j],x[:,144:],s,j,inc,s==j,np.eye(8)[o],q,m,prior.reshape(n,-1),v.reshape(n,-1)))
 return dict(X=X.astype('float32'),m0=m,c0=c,order=order)
def params_forward(d,w):
 X=np.tanh(((d['X']-w['m'])/w['scale'])@w['aw']+w['ab']);X=np.tanh(X@w['bw']+w['bb']);v=X@w['cw']+w['cb'];f=d['m0'];c=d['c0'];off=v[:,18:].reshape(-1,8,2,5);off=off-(off*f[:,:,None,None]).sum(1,keepdims=True);return soft(np.log(np.maximum(f,1.e-30))+v[:,:8]),soft(np.log(np.maximum(c,1.e-30))+v[:,8:18].reshape(-1,1,2,5)+off)
def mix(d,ww):
 h=[params_forward(d,w) for w in ww];f=sum(p for p,c in h)/len(h);J=sum(p[:,:,None,None]*c for p,c in h)/len(h);return f,J/f[:,:,None,None]
def marginal(p,c):return (p[:,:,None,None]*c).sum(1)
def empirical_candidates(stats,inc,first,receipt,ask):
 st=np.array(stats,dtype=float).reshape(2,2).copy();st[first]+=[1.,DU[receipt]];m=np.divide(st[:,1],st[:,0],out=np.zeros(2),where=st[:,0]>0);t=st[None,:,:].repeat(8,0);t[:,ask,0]+=1;t[:,ask,1]+=DU;mu=np.divide(t[:,:,1],t[:,:,0],out=np.zeros((8,2)),where=t[:,:,0]>0);return m,mu
def conjugate(prior,ask,kappa):
 # prior and result both in native coordinates, eight possible receipts
 qs=np.broadcast_to(prior,(8,2,5)).copy();qs[:,ask,:]=(kappa*prior[ask]+FOLD)/(kappa+1);return qs
def choose(vals,allowed):
 return np.concatenate((np.zeros(vals.shape[:-1]+(1,)),np.where(allowed,vals,-np.inf)),axis=-1).argmax(-1)-1
def same_native_cond(c,order):return c[:,:,np.argsort(order),:]
def paper(d,ww,kappa,inc,s,o,j,stats):
 assert len(d['X'])==1
 order=d['order'][0];inv=np.argsort(order);pm,cc=mix(d,ww);p=pm[0];new=cc[0][:,inv,:];old=d['c0'][0][:,inv,:];op=d['m0'][0];new0=marginal(p[None],new[None])[0];old0=marginal(op[None],old[None])[0];con=conjugate(old0,j,kappa);ep,ep1=empirical_candidates(stats,inc,s,o,j)
 V=new@VAL;v=new0@VAL;U=old@VAL;u=old0@VAL;ok0=np.array([bool(inc),False]);ok0[s]=True;ok=ok0.copy();ok[j]=True
 oldstop=int(choose(u,ok0));newstop=int(choose(v,ok0));values=dict(new=V,old=U,new_mask=np.broadcast_to(v,(8,2)),old_mask=np.broadcast_to(u,(8,2)),newprior_olddelta=v[None]+(U-u[None]),oldprior_newdelta=u[None]+(V-v[None]),conjugate=con@VAL,empirical=ep1)
 route={k:choose(y,ok).tolist() for k,y in values.items()};return dict(ask=int(j),first=int(s),firstobs=int(o),inc=int(inc),oldstop=oldstop,newstop=newstop,allowed=ok.astype(int).tolist(),routes=route,old_p=op.tolist(),new_p=p.tolist(),old_c=old.tolist(),new_c=new.tolist(),emp_pre=ep.tolist(),emp_values=ep1.tolist())
class Reader:
 def __init__(self,models,k):self.ws=[dict(np.load(p)) for p in models];self.kappa=float(k)
 def before(self,ctx,inc,s,o,j,stats):return paper(inputs(ctx,inc,s,o,j),self.ws,self.kappa,inc,s,o,j,stats)

