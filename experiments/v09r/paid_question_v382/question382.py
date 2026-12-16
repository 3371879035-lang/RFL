"""Learner for a priced, verifiable question about an upcoming two-stage decision."""
import numpy as np
from scipy.linalg import solve
from collections import defaultdict
ROLES=('practice','more','never','free','random','active')
def signed(zp,z,g):return np.where(zp&~z,-1,(~zp&z&g)!=0).astype(int)
def rid(A,B,lam):return solve(A+lam*np.eye(len(A)),B,assume_a='pos',check_finite=False)
def keys(core,g):return [np.ascontiguousarray(np.r_[v,1 if u==1 else -1],np.float32).tobytes() for v,u in zip(core,g)]
class Book:
    def __init__(self):self.tab={}
    def put(self,kk,Y):
        for key,(a,b) in zip(kk,Y):
            v=self.tab.setdefault(key,np.zeros(8));v+=np.array((1,a,b,max(0,a,b),a>0,a<0,b>0,b<0))
    def read(self,kk):
        a=np.array([self.tab.get(key,np.zeros(8)) for key in kk]);n=a[:,0];m=a[:,1:3]/np.maximum(1,n[:,None]);gap=a[:,3]/np.maximum(1,n)-np.maximum(0,m.max(1));return np.c_[np.log1p(n)/4,m,gap,(a[:,4]*a[:,5]>0),(a[:,6]*a[:,7]>0)]
def design(core,g,p,parent,hist):
    b=p[:,:,2]-p[:,:,0];x=np.c_[core,np.where(g==1,1.,-1.),p[:,0,[0,2]],p[:,1,[0,2]],parent,hist];return x.astype(float),b.astype(float)
class Regression:
    def __init__(self,d):self.A=np.zeros((d,d));self.B=np.zeros((d,2))
    def add(self,x,y,w):
        self.A+=x.T@(w[:,None]*x);self.B+=x.T@(w[:,None]*y)
class Ask:
    def __init__(self,d,cfg):
        self.cfg=cfg;self.pub=Regression(d);self.extra=Regression(d);self.per=[Regression(d) for _ in range(5)];self.W=np.zeros((d,2));self.Wplus=self.W.copy();self.delta=np.zeros((5,d,2))
        self.freq=np.ones(5);self.local={};self.G=Regression(10);self.WG=np.zeros((10,2));self.prev=self.WG.copy()
    def predict(self,x,b,h,kk,g,fake_u):
        n=len(x);i=np.arange(n);p=self.freq/self.freq.sum();counts=np.array([self.local.get(k,np.zeros(5)) for k in kk]);ps=(counts+self.cfg['notice_smooth']*p)/(counts.sum(1,keepdims=True)+self.cfg['notice_smooth'])
        public=b+x@self.W;more=b+x@self.Wplus
        heads=np.clip(public[:,None,:]+np.einsum('nd,sda->nsa',x,self.delta,optimize=True),-1,1);q=np.concatenate((np.zeros((n,5,1)),heads),axis=2);bar=np.sum(ps[:,:,None]*q,axis=1)
        c0=bar.argmax(1);cs=q.argmax(2);u=np.minimum(4,(fake_u[:,None]>=ps.cumsum(1)).sum(1));fake=cs[i,u]
        rows=np.arange(5)[None,:];v=(ps*(q[i[:,None],rows,cs]-q[i[:,None],rows,c0[:,None]])).sum(1)
        m=(ps*(bar[i[:,None],cs]-bar[i,c0,None])).sum(1);switch=(ps*(cs!=c0[:,None])).sum(1);den=np.where(switch>0,switch,1.)
        zz=np.sort(bar,axis=1);z=switch[:,None]*np.c_[np.ones(n),v/den,m/den,h[:,0],h[:,3],h[:,4],h[:,5],g==1,zz[:,-1]-zz[:,-2],switch]
        prior=np.c_[v,m];fit=prior+z@self.WG;prev=prior+z@self.prev
        priority=lambda a:np.abs(v-m)+np.abs((a[:,0]-a[:,1])-(v-m))
        return dict(ps=ps,c0=c0,cs=cs,fake_symbol=u,fake=fake,q=q,bar=bar,z=z,prior=prior,expected=fit,priority=priority(fit),previous_priority=priority(prev),switch=switch,free=np.where(fit[:,1]>0,fake,c0),value=fit[:,0]-np.maximum(0,fit[:,1]),plain=np.c_[np.zeros(n),public].argmax(1),more=np.c_[np.zeros(n),more].argmax(1))
    def update(self,X,B,H,keys0,sel,sym,y,w,extra,ye,seal):
        ix=np.arange(len(sel));a=seal['cs'][sel];base=seal['c0'][sel];ps=seal['ps'][sel];m=np.c_[np.zeros(len(y)),y];v0=m[ix,base];real=m[ix,a[ix,sym]]-v0;imag=(ps*m[ix[:,None],a]).sum(1)-v0
        self.G.add(seal['z'][sel],np.c_[real,imag]-seal['prior'][sel],w);self.prev=self.WG.copy();self.WG=rid(self.G.A,self.G.B,self.cfg['gate_ridge'])
        self.pub.add(X[sel],y-B[sel],w);self.extra.add(X[extra],ye-B[extra],np.ones(len(extra)))
        for s in range(5):
            jj=np.flatnonzero(sym==s);ls=sel[jj];self.per[s].add(X[ls],y[jj]-B[ls],w[jj])
        for j,s,wt in zip(sel,sym,w):
            self.freq[s]+=wt;self.local.setdefault(keys0[j],np.zeros(5))[s]+=wt
        self.W=rid(self.pub.A,self.pub.B,self.cfg['public_ridge']);self.Wplus=rid(self.pub.A+self.extra.A,self.pub.B+self.extra.B,self.cfg['public_ridge'])
        for s,sh in enumerate(self.per):self.delta[s]=rid(sh.A,sh.B-sh.A@self.W,self.cfg['conditional_ridge'])
        return real,imag
def allocation(ids,order,priority,previous,coin,uniform,cap,warm):
    ids=order[np.isin(order,ids)];parts=np.array_split(ids,min(len(ids),cap)) if len(ids) else []
    sel=[];weight=[];shadow=[]
    for h,js in enumerate(parts):
        b=js[np.argmax(priority[js])];bp=js[np.argmax(previous[js])];r=js[int(uniform[h]*len(js))];direct=(not warm and coin[h]<.5);j=b if direct else r;shadow.append(bp if direct else r)
        pi=1/len(js) if warm else .5/len(js)+.5*(b==j);weight.append(len(parts)/(len(ids)*pi));sel.append(j)
    return np.asarray(sel,int),np.asarray(weight,float),np.asarray(shadow,int)
def queries(n,ids,order,rand,score,price,slate):
    gate=np.zeros(n,bool);random=np.zeros(n,bool);ids=order[np.isin(order,ids)]
    for z in range(0,len(ids),slate):
        js=ids[z:z+slate];bb=js[np.argsort(-score[js],kind='stable')];sel=bb[score[bb]>price][:len(js)//2];gate[sel]=True
        rs=np.argsort(rand[js],kind='stable')[:len(sel)];random[js[rs]]=True
    return gate,random
