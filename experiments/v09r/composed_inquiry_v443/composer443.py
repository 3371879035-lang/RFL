from archive443 import *
from scipy.spatial import cKDTree
from world441 import fromctrl
class Atlas:
 def __init__(self,lib):
  meta=rd(H/'bank'/'done.json');rs=[]
  for v in meta['shards']:
   p=H/'bank'/f"part_{v['i']}.npz";assert dig(p)==v['sha']
   with np.load(p) as f0:rs.append(dict(f0))
  d={k:np.concatenate([r[k] for r in rs]) for k in rs[0]};self.rt=d['rt'];self.xm=lib.codec.xm;self.xs=lib.codec.xs;self.x=np.clip((d['x']-self.xm)/self.xs,-7,7);self.tree=cKDTree(self.x);n=2*len(self.rt);self.D=d['D'].reshape(n,16,len(QUERY),11);self.qc=d['qc'].reshape(n,-1);self.fc=d['fc'].reshape(n,6)
  z=d['z'].reshape(n,16,6);ct=np.zeros((n,6,30),'f4');i=np.arange(n)[:,None]
  for j in range(6):np.add.at(ct[:,j],(i,z[:,:,j]),1)
  prior=ct.sum(0)+.2;prior/=prior.sum(-1,keepdims=True);self.fprob=(ct+4*prior[None])/20
 def task(self,x):
  xx=np.clip((x-self.xm)/self.xs,-7,7);dd,ix=self.tree.query(xx,k=160);seen=set();ind=[];ds=[]
  for i,v in zip(ix,dd):
   if self.rt[i] in seen:continue
   seen.add(self.rt[i]);ind.append(i);ds.append(v)
   if len(ind)==24:break
  dist=np.asarray(ds);w=np.exp(-2*(dist-dist.min())/max(1.,np.median(dist)));w=np.repeat(w/w.sum()/2,2);ids=(2*np.asarray(ind)[:,None]+np.arange(2)).ravel();prob=np.zeros((len(w),10,30));prob[:,:4,:6]=1/6;prob[:,4:]=self.fprob[ids];prob/=prob.sum(2,keepdims=True);cost=np.c_[np.full((len(w),4),9.),self.fc[ids]]
  return (w,prob,cost,None),Contents(self.D[ids],self.qc[ids])
class Contents:
 def __init__(self,D,c):
  self.A=D[:,0::2].astype('f8');self.B=D[:,1::2].astype('f8');self.mean=self.A.mean(1);self.square=(self.A*self.A).mean(1);self.c=c
class Question:
 def __init__(self,qi,theta,cut,p,price):
  self.qi=int(qi);self.theta=np.asarray(theta);self.cut=float(cut);self.p=np.asarray(p);self.price=float(price)
 def sign(self,d):return int(d@self.theta>self.cut+1.e-9)
 def code(self):return [self.qi,self.theta.tolist(),self.cut]
class Composer:
 def __init__(self,h,I,cp,contents):
  self.cc=contents;self.h=h;self.I=I;self.cp=cp;self.v=np.array([i for i in range(4) if i!=I]);F=[fullq(I,v) for v in self.v];sgn=np.array([sg(I,v) for v in self.v]);self.w=np.r_[h.rho*h.e[0].w,(1-h.rho)*h.e[1].w];m=len(h.e[0].w);self.wp=self.w[:m]+self.w[m:]
  rr=np.concatenate([a.r[:,F,:] for a in h.e]);den=np.concatenate([np.broadcast_to(a.den[F],(m,3)) for a in h.e]);self.ccost=np.concatenate([a.task[2][:,F] for a in h.e]);mu=(rr@VAL)*sgn;self.R=rr;self.K=rr*((den*mu)[...,None]+sgn[None,:,None]*VAL)/(den[...,None]+1)
  util=np.zeros((len(self.w),4));util[:,self.v]=mu;ex=self.w@util;self.adv=ex;a=int(I if ex[I]>=ex.max()-1.e-15 else ex.argmax());delta=util[:,a,None]-util;po=self.w@np.maximum(delta,0);ne=self.w@np.maximum(-delta,0);opp=np.minimum(po,ne);opp[a]=-1;b=int(opp.argmax());self.ab=[a,b];self.risk=float(opp[b]);self.valid=self.risk>1.e-12
  def single_group(z):
   u=self.w*z;sm=u.sum();return (u[:m]+u[m:])/sm if sm>0 else self.wp.copy()
  self.plus=single_group(np.maximum(delta[:,b],0));self.minus=single_group(np.maximum(-delta[:,b],0))
 def probabilities(self,theta,cut,indices):
  C=self.cc;reads=np.einsum('nhqd,qd->nhq',C.B[:,:,indices,:],theta)>cut[None,None,:]+1.e-9;cnt=reads.sum(1);marg=(self.wp@cnt+.5)/9;return (cnt+2*marg[None,:])/10
 def predict(self,p,price,gamma=1.):
  # p: donor by question; sign bits 0/1. Candidate nomination is committed using expected billed price, never recomputed on seeing the actual receipt price.
  pp=np.concatenate([p,p],axis=0).T;ll=np.stack((1-pp,pp),axis=1);pz=ll@self.w;post=(ll**gamma)*self.w;post/=post.sum(-1,keepdims=True);shape=post.shape[:2];M=post.shape[-1];K=(post@self.K.reshape(M,-1)).reshape(*shape,3,30);ps=(post@self.R.reshape(M,-1)).reshape(*shape,3,30);cs=post@self.ccost
  gain=np.maximum(0,K).sum(-1)*np.maximum(0,1-(self.cp+np.asarray(price)[:,None,None]+cs)/B);n=gain.argmax(-1);i=np.arange(len(pp))[:,None];j=np.arange(2)[None,:];chosen=K[i,j,n];return dict(value=(pz*gain.max(-1)).sum(1),pz=pz,v=self.v[n],keep=chosen>0,pm=ps,posterior=post)
 def best(self,rules):
  C=self.cc;pos=np.einsum('n,nqd->qd',self.plus,C.mean);neg=np.einsum('n,nqd->qd',self.minus,C.mean);mi=np.einsum('n,nqd->qd',self.wp,C.mean);var=np.maximum(0,np.einsum('n,nqd->qd',self.wp,C.square)-mi*mi)
  theta=(pos-neg)/(var+.15);theta/=np.maximum(np.linalg.norm(theta,axis=1,keepdims=True),1.e-12);cut=((pos+neg)*theta).sum(-1)/2;p=self.probabilities(theta,cut,np.arange(len(QUERY)));price=self.wp@C.c;guess=self.predict(p,price);ok=[];seen=set()
  for qi in range(len(QUERY)):
   de=descriptor(qi,rules)
   if de not in seen:ok.append(qi);seen.add(de)
  k=min(ok,key=lambda n:(-guess['value'][n],price[n],n))
  return Question(k,theta[k],cut[k],p[:,k],price[k])
 def foreign(self,code):
  qi,t,c=code;t=np.asarray(t);p=self.probabilities(t[None],np.asarray([c]),np.array([qi]))[:,0];return Question(qi,t,c,p,self.wp@self.cc.c[:,qi])
 def table(self,q,g):
  s=self.predict(q.p[:,None],[q.price],g);return dict(value=float(s['value'][0]),v=s['v'][0],keep=s['keep'][0],pm=s['pm'][0],pz=s['pz'][0],hyp=[float(self.plus@q.p),float(self.minus@q.p)])
def summarize(comp,q,tbl,normalvalue,cz):
 gap=abs(tbl['hyp'][0]-tbl['hyp'][1]);p=tbl['pz'][1];v=tbl['v'];return np.r_[1.,tbl['value']-normalvalue,tbl['value'],normalvalue,comp.risk,gap,p*(1-p),float(v[0]!=v[1]),np.mean(tbl['keep'][0]!=tbl['keep'][1]),q.price/B,comp.cp/B,comp.h.rho,np.max(comp.adv),np.partition(comp.adv,-2)[-2],float(cz%5==2),np.eye(4)[q.qi//6],(q.qi%6+1)/6]
def public_table(comp,q,t):
 return dict(ab=comp.ab,opposition=comp.risk,q=q.code(),forecast_if_first_wins=[1-t['hyp'][0],t['hyp'][0]],forecast_if_second_wins=[1-t['hyp'][1],t['hyp'][1]],pz=t['pz'],by_reading_nom=t['v'],by_last_receipt_keep=t['keep'].astype(int),value=t['value'],price=q.price)

