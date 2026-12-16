"""All policy surfaces consume only x, paid public prefixes and the actor's own receipts. No environment, seeds or held arrays."""
import numpy as np
from itertools import combinations
V=np.array([i//3-i%3 for i in range(9)]);SG=(1+np.sign(V)).astype(int);EYE=np.eye(3)[SG];DIF=(1+np.sign(V[:,None]-V[None,:])).astype(int);D3=np.eye(3)[DIF];BITS=np.array([(i//3-1,i%3-1) for i in range(9)])
Y=np.arange(108)//12;PR=np.arange(108)%12;M=np.where(PR%3==0,4,np.where(PR%3==2,5,PR//3));COMP=SG[Y]*6+M;COMP_MAP=np.eye(18)[COMP]
P5=list(combinations(range(5),2))
def soft(z,axis=-1):
 z=z-z.max(axis,keepdims=True);a=np.exp(z);return a/a.sum(axis,keepdims=True)
def normal(x):return x/x.sum()
def info(j):
 a=j.sum(axis=1);b=j.sum(axis=0);den=a[:,None]*b;mask=j>0;return float((j[mask]*np.log(j[mask]/den[mask])).sum())
def valid_pairs(S):
 r=[]
 for a,b in P5:
  n=int(S[a,1]>0)+int(S[b,1]>0);v=int(n==2 and np.any(S[a]!=S[b]));r.append(3*v+n)
 return [p for p,k in zip(P5,r) if k==max(r)],max(r)==5
def cohort(side,S):
 # Matched visible predicates; never use any action outcome to assign a held trial.
 a,b=side
 diff=((S-a)**2).sum(-1)-((S-b)**2).sum(-1);return np.where(S[:,1]<=0,0,np.where(diff<0,1,np.where(diff>0,-1,0)))
class Model:
 def __init__(self,paths):
  self.nets=[]
  for path in paths:
   with np.load(path) as z:self.nets.append({k:v.astype('f8') for k,v in z.items()})
  self.C=np.concatenate([a['C'] for a in self.nets]);self.A=np.concatenate([a['A'] for a in self.nets]);self.U=self.C@V;self.K=len(self.C)
 def prior(self,x):
  w=[]
  for a in self.nets:
   s=(np.array(x)-a['mu'])/a['sd'];w.append(soft(np.tanh(s@a['f0']+a['f0b'])@a['f1']+a['f1b'])/len(self.nets))
  return np.concatenate(w)
 def local(self,s,d):
  s=np.asarray(s,'f8').reshape(-1,27);parts=[]
  for a in self.nets:
   e=np.tanh(s@a['sh']+a['shb']+a['emb'][d]);k=len(a['C']);ly=(e@a['ly']+a['lyb']).reshape(-1,k,9)+a['by'][d];ly[:,:,[0,8]]=-1e30;py=soft(ly);lm=(e@a['lm']+a['lmb']).reshape(-1,k,1,12)+a['bm'][d][None,:,None,:]+a['link'][d][None,None,:,:];lm[:,:,:,:3]=-1e30
   if d//2==1:lm[:,:,:,np.arange(12)%3!=1]=-1e30
   l=(py[:,:,:,None]*soft(lm)).reshape(len(s),k,108);no=s[:,1]==0;l[no]=0;l[no,:,49]=1;parts.append(l)
  return np.concatenate(parts,axis=1)
 def marginal(self,d,s):
  a=self.A[:,d].copy()
  if s[1]==0:a[:]=0;a[:,49]=1
  else:a[:,PR//3==0]=0;a/=a.sum(1,keepdims=True)
  return a
 def start(self,x):
  w=self.prior(x);cs=self.C@EYE;found=[]
  for d in range(4):
   z=self.A[:,d]@COMP_MAP
   found.append([info((w[:,None]*cs[:,v]).T@z) for v in range(3)])
  d,v=np.unravel_index(np.argmax(found),(4,3));return w,dict(d=int(d),focus_whole=int(v+1),signed_info=found,prior=(w@self.U).tolist())
 def describe(self,w,L,i,j):
  Li,Lj=L[i],L[j];yi=Li.reshape(self.K,9,12).sum(-1);yj=Lj.reshape(self.K,9,12).sum(-1)
  if float(w@((yi-yj)@V))<0:i,j=j,i;Li,Lj=Lj,Li;yi,yj=yj,yi
  h=np.einsum('ki,kj,ijh->kh',yi,yj,D3,optimize=True);jnt=np.einsum('k,kh,kp,kq->hpq',w,h,Li@COMP_MAP,Lj@COMP_MAP,optimize=True);hz=jnt.sum((1,2));cond=np.divide(jnt,hz[:,None,None],out=np.zeros_like(jnt),where=hz[:,None,None]>0)
  view=dict(pair=[i,j],h=hz.tolist(),info=info(jnt.reshape(3,-1)),basis=cond.reshape(3,18,18).tolist(),defined=(hz>0).tolist(),pred_effect=[(w@(yy@BITS)).tolist() for yy in (yi,yj)],pred_sign=[(w@(yy@EYE)).tolist() for yy in (yi,yj)])
  return view,h
 def ask(self,w,d,S,coin):
  S=np.asarray(S,'f2').astype('f8');L=self.local(S,d);pairs,distinct=valid_pairs(S);items=[self.describe(w,L,*pp) for pp in pairs];k=int(np.argmax([q[0]['info'] for q in items]));ur=coin%len(items);return dict(chosen=items[k][0],random=items[ur][0],distinct=distinct,n_pairs=len(items)),L,(items[k][1],items[ur][1])
 def read(self,w,d,ij,Z,L,S,method):
  p=w.copy()
  for a in ij:
   if method=='masked':continue
   ll=self.marginal(d,S[a]) if method=='context_blind' else L[a];p=normal(p*ll[:,Z[a]])
  return p
 def store(self):return np.zeros((3,9),int)
 def rates(self,n,k):
  return self.C if np.isinf(k) else (k*self.C+n[None,:,:])/(k+n.sum(1)[None,:,None])
 def forecast(self,w,n,k):return np.einsum('k,kvy->vy',w,self.rates(n,k))
 def nom(self,w,n,k):return int(np.argmax(self.forecast(w,n,k)@V))+1
 def practice(self,w,n,k,v,y):
  p=normal(w*self.rates(n,k)[:,v-1,y]);cc=n.copy();cc[v-1,y]+=1;return p,cc
 def choose(self,w,n,k,v):return v if (self.forecast(w,n,k)[v-1]@V)>0 else 0

