"""NumPy policy. Conditional response, practical value, and opportunity to retest."""
import numpy as np
DU=np.array([-2,-1,0,0,0,0,1,2],float)
def sym(rec):
 a=np.asarray(rec);u=a[...,1].astype(int);e=a[...,20:28];local=(np.any((e==2)|(e==4),axis=-1)|(a[...,0]>=2))
 return np.where(u<-1,0,np.where(u<0,1,np.where(u>1,7,np.where(u>0,6,np.where(e[...,0]==0,2,np.where(e[...,0]==1,3,np.where(local,5,4))))))).astype(int)
def embedding(w,r,p,c,inc):
 r=np.atleast_2d(r);p=np.asarray(p).reshape(len(r),2,-1);c=np.asarray(c).reshape(len(r),4);inc=np.asarray(inc).reshape(len(r),1);rr=np.tanh(np.tanh(((r-w['rm'])/w['rs'])@w['rw']+w['rb'])@w['rhw']+w['rhb']);pp=np.tanh(((p-w['xm'])/w['xs'])@w['pw']+w['pb'])
 return np.column_stack((rr,pp.reshape(len(r),-1),pp[:,0]*pp[:,1],r[:,:34],p[:,:,-14:].reshape(len(r),-1),c,inc)).astype('float32')
def soft(x):
 e=np.exp(x-x.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)
def prediction(w,x):
 g=np.tanh(np.tanh(((x-w['xm'])/w['xs'])@w['aw']+w['ab'])@w['bw']+w['bb']);pr=soft(g@w['pw']+w['pb']);L=soft((g@w['lw']+w['lb']).reshape(-1,pr.shape[-1],2,8));return pr.astype(float),L.astype(float)
def best(v,ok):return np.concatenate((np.zeros(v.shape[:-1]+(1,)),np.where(ok,v,-np.inf)),-1).argmax(-1)-1
def getv(v,a):return np.where(a<0,0.,np.take_along_axis(v,np.maximum(a,0)[...,None],-1)[...,0])
def views(pr,L,inc,H):
 # H is a chronological list of (side, visible signature), never future payoffs.
 n=len(pr); ii=np.arange(n);inc=np.broadcast_to(np.asarray(inc,bool),(n,));ok=np.column_stack((inc,np.zeros(n,bool)));q=pr.copy()
 for s,o in H:
  s=np.broadcast_to(s,(n,)).astype(int);o=np.broadcast_to(o,(n,)).astype(int);q*=L[ii,:,s,o];q/=q.sum(-1,keepdims=True);ok[ii,s]=True
 U=L@DU;v=np.einsum('nz,nza->na',q,U);old=best(v,ok) if H else np.where(inc,0,-1);base=getv(v,old);M=np.einsum('nz,nzjo->njo',q,L);J=np.einsum('nz,nzjo,nza->njoa',q,L,U,optimize=True);vv=J/M[...,None];allowed=ok[:,None,:]|np.eye(2,dtype=bool)[None,:,:];route=best(vv,allowed[:,:,None,:]);a_pre=best(np.broadcast_to(v[:,None,:],(n,2,2)),allowed);stop_if=getv(np.broadcast_to(v[:,None,:],(n,2,2)),a_pre)
 ev=(M*getv(vv,route)).sum(-1)-base[:,None];info=ev-(stop_if-base[:,None]);return dict(q=q,L=L,v=v,ok=ok,old=old,base=base,M=M,vv=vv,route=route,pre=a_pre,ev=ev,info=info)
def value_features(a,inc,H):
 v=a['v'];n=len(v);M=a['M'];old=a['old'];ss=np.broadcast_to(np.asarray(H[-1][0] if H else -1,int),(n,));oo=np.broadcast_to(np.asarray(H[-1][1] if H else -1,int),(n,));o=np.asarray(inc).astype(float)+np.zeros(n);mf=M[...,0]+M[...,1];pf=M[...,6]+M[...,7];ev=a['ev'];info=a['info'];du=a['vv']-v[:,None,None,:];delta=du[...,1]-du[...,0];se=(M*abs(delta)).sum(-1);sig=np.sqrt((M*delta**2).sum(-1));chg=(M*(a['route']!=old[:,None,None])).sum(-1);chgpre=(M*(a['route']!=a['pre'][:,:,None])).sum(-1)
 outs=[]
 for j in (0,1):
  dj=int(len(H)>0);lj=(ss==j).astype(float);var=np.column_stack((np.ones(n),o,np.full(n,dj),np.full(n,j),lj,a['ok'][:,j],v[:,j],v[:,1-j],a['base'],ev[:,j],info[:,j],chg[:,j],chgpre[:,j],se[:,j],sig[:,j],pf[:,j],mf[:,j],M[:,j,2],M[:,j,5],oo==2,oo==3,oo==4,oo==5,np.where(oo<0,0.,DU[np.maximum(oo,0)]),ev[:,j]*o,ev[:,j]*dj,ev[:,j]*lj,info[:,j]*dj,chg[:,j]*dj,(v[:,j]-v[:,1-j])*o))
  outs.append(var)
 return np.stack(outs,1)
class Model:
 def __init__(self,embedpath,files,critic):
  self.encoder=dict(np.load(embedpath));self.ws=[dict(np.load(p)) for p in files];z=np.load(critic);self.b=z['b'];self.m=z['m'];self.s=z['s']
 def prepare(self,root,px,stats,inc):
  x=embedding(self.encoder,root,px[:2],stats,inc);ps,ls=zip(*(prediction(w,x) for w in self.ws));return np.concatenate(ps,-1)/len(ps),np.concatenate(ls,1)
 def view(self,bundle,inc,H):
  a=views(*bundle,[inc],H);f=value_features(a,[inc],H);a['bid']=a['ev']+((f-self.m)/self.s)@self.b;return a

