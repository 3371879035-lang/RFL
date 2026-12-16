"""Only public history and already purchased receipts enter a decision. I/O and latent dynamics live outside this module."""
from base444 import *
class BothAtlas(Atlas):
 def __init__(self,L):
  super().__init__(L);meta=rd(N/'bank'/'done.json');ss=[];cs=[];rs=[]
  for t in meta['shards']:
   p=N/'bank'/f"part_{t['i']}.npz";assert dig(p)==t['sha']
   with np.load(p) as d:ss.append(d['S']);cs.append(d['cost']);rs.append(d['rt'])
  assert np.array_equal(self.rt,np.concatenate(rs));self.side=np.concatenate(ss).reshape(-1,16,len(QUERY),14);self.lcost=np.concatenate(cs).reshape(-1,16,len(QUERY))
 def lookup(self,x):
  xx=np.clip((x-self.xm)/self.xs,-7,7);dd,ii=self.tree.query(xx,k=160);seen=set();ix=[];ds=[]
  for i,dist in zip(ii,dd):
   if self.rt[i] in seen:continue
   ix.append(i);ds.append(dist);seen.add(self.rt[i])
   if len(ix)==24:break
  t,c=self.task(x);ds=np.array(ds);w=np.exp(-2*(ds-ds.min())/max(1.,np.median(ds)));assert np.allclose(t[0],np.repeat(w/w.sum()/2,2));return t,c,(2*np.array(ix)[:,None]+np.arange(2)).ravel()
def projection(data,co):
 m=data.mean(1);ma=co.plus@m;mb=co.minus@m;vv=np.maximum(0,co.wp@((data*data).mean(1))-(co.wp@m)**2);h=(ma-mb)/(vv+.15);h/=max(1e-12,np.linalg.norm(h));return h,float(.5*(ma+mb)@h)
class Signed:
 def __init__(self,co,q,atlas,ids):
  self.co=co;self.q=q;side=atlas.side[ids,:,q.qi,:].astype('f8');self.th,self.cut=projection(side[:,0::2],co);s=(side[:,1::2]@self.th>self.cut+1e-9).astype(int);z=(co.cc.B[:,:,q.qi,:]@q.theta>q.cut+1e-9).astype(int);cnt=np.stack([(2*s+z==j).sum(1) for j in range(4)],1)
  # The margins of one four-cell table, not the product of two independent pieces of evidence.
  base=(co.wp@cnt+.25)/9;self.j=(cnt+2*base)/10;self.left=self.j.reshape(-1,2,2).sum(2);self.rp=self.j.reshape(-1,2,2).sum(1);assert np.allclose(self.rp[:,1],q.p);self.lp=float(co.wp@atlas.lcost[ids,:,q.qi].mean(1));self.full=q.price;self.sh=np.stack([co.plus@self.left,co.minus@self.left]);self.jh=np.stack([co.plus@self.j,co.minus@self.j])
 def bit(self,y):return int(np.asarray(y)@self.th>self.cut+1.e-9)
 def table(self,level,g):
  lik=self.left if level==1 else self.j;cost=self.lp if level==1 else self.full;co=self.co;w=co.w;lk=np.concatenate([lik,lik]).T;post=w*lk**g;post/=post.sum(1,keepdims=True);pr=lk@w;n=len(pr);pm=(post@co.R.reshape(len(w),-1)).reshape(n,3,30);K=(post@co.K.reshape(len(w),-1)).reshape(n,3,30);cc=post@co.ccost;A=np.maximum(0,K).sum(2)*np.maximum(0,1-(co.cp+cost+cc)/B);nom=A.argmax(1);ij=np.arange(n);v=co.v[nom];prior=(pm[ij,nom]@VAL)*np.array([sg(co.I,int(x)) for x in v]);return dict(p=pr,v=v,keep=K[ij,nom]>0,pre=np.where(prior>0,v,co.I),val=A[ij,nom],p_confirmation=pm[ij,nom])
def switches(one,two,s):
 ids=[2*s,2*s+1];q=two['p'][ids]/max(1e-15,one['p'][s]);diff=(two['v'][ids]!=one['v'][s]);cmp=np.where(diff,1.,(two['p_confirmation'][ids]*np.abs(two['keep'][ids].astype(float)-one['keep'][s].astype(float))).sum(1));return float(q@diff),float(q@cmp)
def features(q,co,one,two,xold,normal):
 p=one['p'];j=two['p'].reshape(2,2);v=two['val'].reshape(2,2);cond=j/p[:,None];fv=(v*cond).sum(1);d=fv-one['val'];fut=j.ravel()@two['val'];sc=p@one['val'];nd=np.array([switches(one,two,s) for s in range(2)])
 x0=np.r_[xold,(q.lp/B),(q.full-q.lp)/B,sc-normal,fut-normal,p@np.maximum(one['val'],fv)-normal,p[1],q.sh[0,1]-q.sh[1,1],p@nd,(one['v'][0]!=one['v'][1]),np.max(d),np.min(d)]
 x1=np.stack([np.r_[x0,s,p[s],cond[s,1],d[s],one['val'][s],fv[s],*nd[s],q.jh[0,2*s+1]/q.sh[0,s]-q.jh[1,2*s+1]/q.sh[1,s]] for s in (0,1)])
 return x0,x1,np.r_[sc-normal,fut-normal,p@np.maximum(one['val'],fv)-normal,d]
def signature(tab):return dict(p=tab['p'],v=tab['v'],keep=tab['keep'].astype('u1'),pre=tab['pre'],val=tab['val'])
def private_plan(tab,idx,price):
 return dict(v=int(tab['v'][idx]),extra=int(price),h=None,keep=tab['keep'][idx],mask=int(tab['pre'][idx]))
def issueleft(board,tape,qi,rules):
 a,b,tm,stop=descriptor(qi,rules);l=LivePath(board,tape,a);l.go(stop);did=l.s.did[tm] if len(l.s.did)>tm else None;sc=sidevec(l.s.e.live,did,l.public.get(tm,[]),l.public.get(stop,[]));return l,np.asarray(sc),len(l.s.sub)
def issueright(left,board,tape,qi,rules):
 a,b,tm,stop=descriptor(qi,rules);r=LivePath(board,tape,b);r.go(stop);aa=left.s.did[tm] if len(left.s.did)>tm else None;bb=r.s.did[tm] if len(r.s.did)>tm else None;data=make_delta(left.s.e.live,r.s.e.live,aa,bb,left.public.get(stop,[]),r.public.get(stop,[]));return r,np.asarray(data),len(r.s.sub)

