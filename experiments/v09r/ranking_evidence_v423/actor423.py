import numpy as np
from itertools import permutations
from actor422 import features,apply
ORD=np.array(list(permutations(range(3))),dtype=int) # 0 original, 1/2 whole; descending
def ranks(y):
 a=np.concatenate((np.zeros(y.shape[:-1]+(1,)),y),-1)[...,ORD];ok=np.all(a[...,:-1]>=a[...,1:],-1);return (ok/ok.sum(-1,keepdims=True)).astype(np.float32)
def cond_rule(bits,O,Y,wt,q,inc,f):
 K=len(wt);e=1/(6/max(1e-9,wt@wt));z=bits[:,:6,q].reshape(-1,len(f)).astype('f');code=O[:,:6,q].ravel();W=(np.eye(5,dtype='f')[code]*(np.repeat(wt,6)/6)[:,None]).T;cnt=W.sum(1).astype('f');pairs=[(q+1,0)]
 if inc>=0 and q!=inc:pairs.extend(((inc+1,0),(q+1,inc+1)))
 yy=np.concatenate((np.zeros((K,2,1)),Y),-1);m=np.stack([yy[:,:,a]-yy[:,:,b] for a,b in pairs],-1)
 m=np.repeat(m,6,axis=0);M=(W[:,None,None,:]*(m.transpose(1,2,0)[None,:,:,:])).reshape(-1,len(code)).astype('f');WW=np.concatenate((W,M)).astype('f');base=M.sum(-1).reshape(5,2,len(pairs))/np.maximum(cnt[:,None,None],1e-10)
 def score(A):
  rr=WW@A;prob=rr[:5]/np.maximum(cnt[:,None],1e-10);cov=rr[5:].reshape(5,2,len(pairs),-1)-rr[:5,None,None,:]*base[:,:,:,None];return (cov[:,0]*cov[:,1]/(cnt[:,None,None]*prob[:,None,:]*(1-prob[:,None,:])+e)).sum((0,1))/len(pairs)
 s=score(z);a=int(s.argmax());best=float(s[a]);rule=[(a,True)] if best>1e-10 else []
 if rule:
  for va in [True,False]:
   k=z[:,a:a+1] if va else 1-z[:,a:a+1]
   for vb in [True,False]:
    v=score(k*(z if vb else 1-z));v[f==f[a]]=-np.inf;b=int(v.argmax())
    if v[b]>best+1e-10:best=float(v[b]);rule=[(a,va),(b,vb)]
 return [[int(i),bool(v)] for i,v in rule],best
def evidence(O,bits,rule,q,H,wt,eff,prior):
 B=apply(bits[:,6:,q],rule);codes=B.astype(int)*5+O[:,6:,q];count=(np.eye(10,dtype='f')[codes].sum(1).T@(H*wt[:,None]))*eff
 sup=np.ones(10) if rule else np.r_[np.zeros(5),np.ones(5)];pool=count.sum(1)+.5*sup;pool/=pool.sum();return (count+2*pool[:,None])/(count.sum(0,keepdims=True)+2)
def prep(B,Yhalf,p,tok,x,inc,oldrule=None):
 from actor421 import D
 ix=p['near'];j=p['j'];v=int(D[tok]);O=B.O[ix];bits=B.bits[ix];wt0=p['w'];ref=(O[:,:6,j]==v);n=len(ix);a=(n*6*(wt0@ref.mean(1))+.5)/(n*6+2.5);wt=wt0*(ref.sum(1)+a)/7;wt=wt/wt.sum();ef=1/(wt@wt);Y=Yhalf[ix];rh=ranks(Y);H=rh.mean(1);wH=wt@H;prior=(ef*wH+.5)/(ef+3);m=wt@Y.mean(1);cross=np.einsum('i,ith,ita->ha',wt,rh,Y[:,::-1,:],optimize=False)/2;uh=(ef*cross+2*m)/(ef*wH[:,None]+2)
 if oldrule is None:oldrule=B.propose(ix,wt0,j,v,x)[0]
 rules=[];scores=[];L=[];Lo=[];base=int(p['a'][tok])
 for q in (0,1):
  rule,sc=cond_rule(bits,O,Y,wt,q,base,B.features);rules.append(rule);scores.append(sc);L.append(evidence(O,bits,rule,q,H,wt,ef,prior));Lo.append(evidence(O,bits,oldrule,q,H,wt,ef,prior))
 A=p['mu'][tok];ctx=np.r_[A,m,prior,p['h'],p['l'],np.log1p(p['cnt'].ravel()),j,inc,np.eye(3)[base+1],np.eye(5)[v],np.log1p(-np.log(max(p['h'][v],p['l'][v],1e-12))),x]
 return dict(x=ctx.astype('f'),A=A.astype('f'),pi=prior.astype('f'),U=uh.astype('f'),rank=np.asarray(L,'f'),incident=np.asarray(Lo,'f'),rules=rules,oldrule=[[int(k),bool(b)] for k,b in oldrule],scores=scores,base=base,j=j,v=v)
def soft(z):
 a=np.exp(z-z.max(-1,keepdims=True));return a/a.sum(-1,keepdims=True)
def engine(z,weights,mode):
 p=z['pi'].astype(float);A=z['A'];U=z['U'];L=z['incident' if mode=='incident' else 'rank'].astype(float).reshape(2,2,5,6);x=(z['x']-weights['m'])/weights['sc'];h=np.tanh(x@weights['W0']+weights['b0']);o=np.tanh(h@weights['W1']+weights['b1'])@weights['W2']+weights['b2'];pi=soft(np.log(p)+o[:6]);ty,tb,sy,sz=np.logaddexp(0,o[6:10]+.5413249);u=A+o[10:12];val=u+(U-pi@U)*np.array([sy,sz]);Ly=L.sum(1);ry=Ly@p;v=ry[...,None]*np.exp(ty*(np.log(Ly+1e-30)-np.log(ry[...,None]+1e-30)));v/=v.sum(1,keepdims=True);lb=L/np.maximum(Ly[:,None,:,:],1e-30);rb=(L@p)/ry[:,None,:];b=rb[...,None]*np.exp(tb*(np.log(lb+1e-30)-np.log(rb[...,None]+1e-30)));b/=np.maximum(b.sum(1,keepdims=True),1e-30);joint=b*v[:,None,:,:]*pi
 mass=joint.sum(-1);pv=joint.sum(1);ph=pv/pv.sum(-1,keepdims=True);post=np.divide(joint,mass[...,None],out=np.broadcast_to(ph[:,None,:,:],joint.shape).copy(),where=mass[...,None]>0);sg=ph@val;mu=post@val
 if mode=='sign':mu=np.broadcast_to(sg[:,None],mu.shape);post=np.broadcast_to(ph[:,None],post.shape)
 return dict(mass=mass,post=post,pi=pi,u=u,mu=mu,sign=sg,ph=ph,val=val,L=(b*v[:,None,:,:]))
def routes(mu,inc):
 l=np.eye(2,dtype=bool)
 if inc>=0:l[:,inc]=True
 y=np.where(l[:,None,None,:],mu,-np.inf);x=np.concatenate((np.zeros(y.shape[:-1]+(1,)),y),-1);return x.argmax(-1)-1,x.max(-1)
def choose(e,base,j):
 rt,y=routes(e['mu'],base);g=(e['mass']*y).sum((1,2));q=(1-j if abs(g[1]-g[0])<1e-11 else int(g.argmax()));return q,rt,g
