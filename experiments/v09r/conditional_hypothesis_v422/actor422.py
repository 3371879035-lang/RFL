"""A condition is proposed from an already observed trajectory. Only a different whole trial can test it."""
import numpy as np
from public422 import key_input,FN
VAL=np.arange(-2,3)
def soft(x):
 x=x-x.max(axis=-1,keepdims=True);p=np.exp(x);return p/p.sum(-1,keepdims=True)
def features(x,f,c):return np.asarray(x)[...,f]>c
def format_rule(rule,f,c):
 return ' & '.join(FN[f[i]]+(' > ' if v else ' <= ')+format(float(c[i]),'.5g') for i,v in rule) or '(no supported condition)'
def apply(bits,rule):
 if not rule:return np.ones(np.asarray(bits).shape[:-1],bool)
 r=bits[...,rule[0][0]]==rule[0][1]
 for i,v in rule[1:]:r=r&(bits[...,i]==v)
 return r
class Bank:
 def __init__(self,file):
  w=dict(np.load(file));self.__dict__.update(w);self.bits=np.unpackbits(w['bits'],axis=-1,count=len(w['cuts'])).astype(bool);self.norm=(self.emb*self.emb).sum(-1)
 def neighbors(self,key):
  x=((key-self.m)/self.sc)@self.PCA;dist=np.maximum(0,self.norm[None]+(x*x).sum(-1)[:,None]-2*x@self.emb.T);k=min(64,len(self.norm));part=np.argpartition(dist,k-1,axis=1)[:,:k];v=np.take_along_axis(dist,part,1);order=np.argsort(v,axis=1,kind='stable');ix=np.take_along_axis(part,order,1);dv=np.take_along_axis(v,order,1);w=np.exp(-dv/np.maximum(1e-4,dv[:,-1:]));return ix,w/w.sum(-1,keepdims=True)
 def propose(self,idx,weight,j,sign,anchor):
  wa=weight.astype(float);K=len(wa);O=self.O[idx];d=O[:,:6,j];match=d==sign;bits0=features(anchor,self.features,self.cuts);B=self.bits[idx,:6,j,:]==bits0
  # Within-case association: between two easy/hard roots is not an explanation for a within-root outcome change.
  res=wa[:,None]*(match-match.mean(1,keepdims=True))/6
  def score(A):
   freq=A.mean(1);var=(wa[:,None]*freq*(1-freq)).sum(0);cov=np.einsum('it,itp->p',res,A,optimize=False);return cov/np.sqrt(var+1/(6*K))
  sc=score(B);one=int(np.argmax(sc));g=float(sc[one]);rule=[];pos=[];bestmask=None
  if g>1e-10:
   pos=[one];bestmask=B[:,:,one];C=B&bestmask[:,:,None];cp=score(C);cp[self.features==self.features[one]]=-np.inf;two=int(np.argmax(cp))
   if cp[two]>g+1e-10:g=float(cp[two]);pos.append(two);bestmask=C[:,:,two]
   rule=[(i,bool(bits0[i])) for i in pos]
  # Same-history frequency control: comparable arity/prevalence, not selected for explaining the observed signed feedback.
  alt=[]
  if pos:
   order=np.roll(np.arange(len(sc)),(pos[0]+len(sc)//2)%len(sc));tar=float(np.dot(wa,bestmask.mean(1)));best=np.inf
   for head in ([-1] if len(pos)==1 else order[:8]):
    C=B if head<0 else B&B[:,:,head,None];prob=wa@C.mean(1);df=abs(prob-tar);df[(prob<=0)|(prob>=1)|np.all(C==bestmask[:,:,None],axis=(0,1))]=np.inf
    if head>=0:df[self.features==self.features[head]]=np.inf
    l=int(np.argmin(df));v=float(df[l])
    if v<best:best=v;alt=[(k,bool(bits0[k])) for k in ([l] if head<0 else [int(head),l])]
  # First signed observation counted once for neighboring-case relevance; its matching path is not extra confirmation.
  yo=wa@match.mean(1);ps=(match.sum(1)+(K*6*yo+.5)/(K*6+2.5))/7;postw=wa*ps;postw/=postw.sum()
  return rule,alt,max(0.,g),postw
 def tables(self,idx,w,rule):
  K=len(w);Y=self.Y[idx].astype(float);O=self.O[idx,6:,:];events=np.eye(5)[O];cnt=events.sum(1);pool=(np.einsum('i,iqv->qv',w,cnt)*K+.5)/(K*6+2.5);lv=(cnt+pool)/7
  m=w@Y;B=np.ones(O.shape,bool) if not rule else apply(self.bits[idx,6:,:,:],rule);hit=(events*B[:,:,:,None]).sum(1);wct=np.einsum('i,iqv->qv',w,cnt);wh=np.einsum('i,iqv->qv',w,hit)
  rate=(K*wh+.5)/(K*wct+1);rh=(hit+rate)/(cnt+1) if rule else np.ones_like(lv)
  lp=np.stack((lv*(1-rh),lv*rh),axis=2);mass=np.einsum('i,iqbv->qbv',w,lp);num=np.einsum('i,iqbv,ia->qbva',w,lp,Y);pv=mass.sum(1);mv=num.sum(1)/pv[:,:,None];mb=np.divide(num,mass[:,:,:,None],out=np.broadcast_to(mv[:,None,:,:],num.shape).copy(),where=mass[:,:,:,None]>0);return dict(p=mass,mu=mb,mv=mv,m=m)
 def prepare(self,idx,w,j,v,x):
  rule,alt,sc,postw=self.propose(idx,w,j,v,x);return dict(rule=rule,alt=alt,score=sc,mine=self.tables(idx,postw,rule),placebo=self.tables(idx,postw,alt))
def context_vec(hp,lp,own,score):return np.array([1.,np.log1p(-np.log(np.clip(max(hp,lp),1e-10,1.))),float(own==0),score],float)
def forecast(table,anchor,x,model,mask=False,fixed=False):
 p=table['p'];mu=table['mu'];mv=table['mv'];m=table['m'];x=(x-model['m'])/model['scale'];v=x@model['theta'];ww=soft(v[:3]);g=1/(1+np.exp(-np.clip(v[3],-60,60)));g=0. if mask else g
 null=p.sum(-1,keepdims=True)*p.sum(1,keepdims=True);pm=(1-g)*null+g*p;gg=np.divide(g*p,pm,out=np.full_like(pm,g),where=pm>0)
 tau=np.full_like(gg,g) if fixed else gg
 out=ww[0]*anchor[None,None,None,:]+ww[1]*m[None,None,None,:]+ww[2]*((1-tau[:,:,:,None])*mv[:,None,:,:]+tau[:,:,:,None]*mu)
 prior=ww[0]*anchor+(ww[1]+ww[2])*m
 return dict(pm=pm,null=null,pg=p,mu=out,prior=prior,g=float(g),gp=gg,w=ww)
def routes(out,base):
 # Original (-1), the incumbent from t4, and the candidate just physically checked.
 ok=np.eye(2,dtype=bool)
 if base>=0:ok[:,base]=True
 x=np.where(ok[:,None,None,:],out,-np.inf);return np.concatenate((np.zeros(x.shape[:-1]+(1,)),x),-1).argmax(-1)-1
def query(b,start,inc):
 rt=routes(b['mu'],inc);vv=np.concatenate((np.zeros(rt.shape+(1,)),b['mu']),-1);opt=np.take_along_axis(vv,(rt+1)[...,None],-1)[...,0];val=(b['pm']*opt).sum((1,2));j=(1-start if abs(val[1]-val[0])<=1e-12 else int(val.argmax()));return j,rt,val
