"""Portable chooser: forecast which paid whole test would change the retained action usefully."""
import numpy as np
from actor418 import embedding,prediction,views,value_features
DVAL=np.array([-2.,-1,0,0,0,0,1,2])
def context(m,root,px,stats,inc):
 if np.asarray(root).ndim==1:root=np.asarray(root)[None];px=np.asarray(px)[:2][None];stats=np.asarray(stats)[None]
 x=embedding(m.encoder,root,px,stats,inc);ps,ls=zip(*(prediction(w,x) for w in m.ws));return x,np.concatenate(ps,1)/len(m.ws),np.concatenate(ls,1)
def describe(m,x,pr,L,inc,first,obs,v0=None):
 n=len(x);i=np.arange(n);s=np.broadcast_to(first,(n,)).astype(int);o=np.broadcast_to(obs,(n,)).astype(int);inc=np.broadcast_to(inc,(n,));H=[(s,o)];v0=views(pr,L,inc,[]) if v0 is None else v0;v=views(pr,L,inc,H);vf=value_features(v,inc,H);bid=v['ev']+((vf-m.m)/m.s)@m.b
 # Translate native labels to original/repeat/switch.
 def canonical(route):
  return np.where(route<0,0,1+(route!=s.reshape((n,)+(1,)*(route.ndim-1))))
 routes=[];resp=[];sidefeat=[];U=L@DVAL
 for j in (s,1-s):
  route=canonical(v['route'][i,j]);one=np.eye(3)[route];routes.append(route);response=np.einsum('nzo,noa->nza',L[i,:,j,:],one);resp.append(response);sidefeat.append(np.column_stack((v0['v'][i,j],v['v'][i,j],bid[i,j],v['ev'][i,j],v['info'][i,j],v['M'][i,j],(one*v['M'][i,j,:,None]).sum(1),v['vv'][i,j,:,s],v['vv'][i,j,:,1-s])))
 A,B=resp;z=v['q'];co=z[:,:,None,None]*A[:,:,:,None]*B[:,:,None,:];p0=co.sum(1);us=np.stack((np.zeros_like(z),U[i,:,s],U[i,:,1-s]),-1);df=us[:,:,None,:]-us[:,:,:,None];num=(co*df).sum(1);g0=np.divide(num,p0,out=np.zeros_like(num),where=p0>0);p0=p0.reshape(n,9);g0=g0.reshape(n,9);raw=v['ev'][i,1-s]-v['ev'][i,s];dg=bid[i,1-s]-bid[i,s]
 # Encoder public root and program embeddings, mapped to repeat/switch rather than native ID.
 rx=x[:,:48];pp=x[:,48:144].reshape(n,2,48);struct=x[:,192:];f1=np.column_stack((rx,pp[i,s],pp[i,1-s],struct,np.eye(8)[o],s,inc,v0['M'][i,s],v0['M'][i,s,o],z,sidefeat[0],sidefeat[1],p0,g0,raw,dg))
 orient_old=canonical(v['old']);return dict(X=f1.astype('float32'),p0=p0,g0=g0,raw=raw,oldgap=dg,route=np.stack(routes,1),pre=canonical(v['pre'][i[:,None],np.stack((s,1-s),1)]),stop=orient_old,evr=v['ev'][i,s],evs=v['ev'][i,1-s],pfirst=v0['M'][i,s])
def ridge(d,w):return d['raw']+w['bias']+((d['X']-w['m'])/w['scale'])@w['b']
def forward(d,w):
 t=np.tanh(((d['X']-w['m'])/w['scale'])@w['aw']+w['ab']);t=np.tanh(t@w['hw']+w['hb']);Y=t@w['ow']+w['ob'];sc=Y[:,:9];sc-=sc.max(1,keepdims=True);p=d['p0']*np.exp(sc);p=p/p.sum(1,keepdims=True);gap=(d['g0']+Y[:,9:])*(1-np.eye(3)).ravel()[None];return p,p*gap
def forecasts(d,ws):
 v=[forward(d,w) for w in ws];p=sum(z[0] for z in v)/len(v);num=sum(z[1] for z in v)/len(v);return num.sum(1),p,num
def side(delta,oldgap,first=0):
 # The tolerance denotes arithmetic zero, not an adoption margin.
 return np.where(np.abs(delta)<=1e-12,np.where(np.asarray(oldgap)==0,first,np.asarray(oldgap)>0),np.asarray(delta)>0).astype(int)
class Chooser:
 def __init__(self,files,rfile):self.ws=[dict(np.load(p)) for p in files];self.r=dict(np.load(rfile))
 def predict(self,d):
  gap,p,num=forecasts(d,self.ws);rd=ridge(d,self.r);return gap,rd,p,num
 def book(self,m,ctx,inc,s):
  x,pr,L=ctx;S=np.full(8,s);v0=views(pr,L,[inc],[]);pm=v0['M'][0,s];ds=describe(m,np.repeat(x,8,0),np.repeat(pr,8,0),np.repeat(L,8,0),np.full(8,inc),S,np.arange(8));gg,_,_,_=self.predict(ds);prior=float(pm@gg);tie=float(pm@ds['oldgap']);return int(side(prior,tie,s)),prior,gg.tolist()

