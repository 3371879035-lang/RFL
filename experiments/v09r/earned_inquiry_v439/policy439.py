"""Frozen inference; no simulated root, evaluator outcome, future tape, or shadow input."""
from memory439 import ar,H,OO,LOCAL,QQ,np,rd,dig,cKDTree,neighbor_indices,U,EYE,LAG
B=128.;K=4.;LID=1;WHOLE=1+LOCAL;NQ=QQ+1;E3=np.eye(3)[1+np.sign(U).astype(int)]
def soft(x):
 a=np.exp(x-np.max(x,axis=-1,keepdims=True));return a/a.sum(axis=-1,keepdims=True)
def embed(x,m):
 z=x@m['W']+m['b'];v=(z/(1+np.exp(-np.clip(z,-60,60))))@m['W2']+m['b2'];return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)
class Library:
 def __init__(self):
  self.don=ar('don');self.ids=ar('id')[ar('tr')];self.tree=cKDTree(self.don);self.fr=ar('freq');self.pc=ar('prices');self.models=[];self.de=[]
  with np.load(H/'arrays'/'scale.npz') as f:self.sc=dict(f)
  D=np.c_[self.don,ar('rs'),np.ones(len(self.don),'f4')].astype('f4')
  lock=rd(H/'fit'/'lock.json')
  for z in lock['members']:
   m=z['best'];p=H/'fit'/m['file'];assert dig(p)==m['sha']
   with np.load(p) as f:mm=dict(f)
   self.models.append(mm);self.de.append(embed(D,mm))
 def prep(self,x):
  x=np.clip((np.array(x,'f4')-self.sc['mu'])/self.sc['sd'],-7,7);ids=neighbor_indices(x,self.tree,self.don,-1,self.ids,self.sc['anchors']);return x,np.asarray(ids,int)
 def mixture(self,prep,r=None):
  x,ix=prep;rr=np.zeros_like(self.sc['mr']) if r is None else np.clip((r-self.sc['mr'])/self.sc['sr'],-7,7)
  q=np.r_[x,rr,float(r is not None)].astype('f4');w=np.mean([soft(float(m['temp'])*(v[ix]@embed(q,m))) for m,v in zip(self.models,self.de)],0,dtype='f8');w/=w.sum()
  return w,self.fr[ix].astype('f8'),self.pc[ix].astype('f8')
class Plan:
 def __init__(self,mix,paid,v0,y0):
  w,p,c=mix;self.w=w;self.p=p;self.c=c;self.paid=paid;self.v0=v0;self.y0=y0
  n=np.zeros((3,9));K0=K
  if y0 is not None:n[v0-1,y0]=1.
  al=K0*p[:,LOCAL:,:9]+n;den=K0+n.sum(1);rf=al/den[None,:,None];s=al@U;raw=rf*(s[:,:,None]+U)/(den[None,:,None]+1)
  L=np.zeros((NQ,len(w),OO));L[0,:,0]=1;L[1:]=p.transpose(1,0,2);L[WHOLE:,:,:9]=rf.transpose(1,0,2);cp=np.zeros_like(L);cp[1:]=c.transpose(1,0,2);self.L=L;self.cp=cp;self.rf=rf
  W=(L*w[None,:,None]).transpose(0,2,1);M=W.sum(2);wc=W*cp.transpose(0,2,1);self.mass=M
  N=(W@raw.reshape(len(w),27)).reshape(NQ,OO,3,9);Cc=c[:,LOCAL:,:9];A=N*(1-paid/B)-(wc@raw.reshape(len(w),27)).reshape(NQ,OO,3,9)/B-(W@(raw*Cc).reshape(len(w),27)).reshape(NQ,OO,3,9)/B
  for vv in range(3):
   j=WHOLE+vv;take=np.arange(9);wt=W[j,:9].T;df=den[vv]
   prediction=(al[:,vv,None,:]+np.eye(9)[None,:,:])/(df+1)
   coef=prediction*(s[:,vv,None,None]+U[None,:,None]+U[None,None,:])/(df+2)
   N[j,:9,vv]=np.einsum('io,ioy->oy',wt,coef)
   A[j,:9,vv]=np.einsum('io,ioy->oy',wt,coef*(1-(paid+cp[j,:,:9,None]+Cc[:,vv,None,:])/B))
  self.net=N;self.area=A;self.keep=(N>0);vv=(A*self.keep).sum(-1);self.nom=vv.argmax(-1);self.score=vv.max(-1).sum(1);self.cost=(wc.sum(2)).sum(1)
 def best(self,inds):
  ii=np.asarray(inds,int);values=self.score[ii];mx=values.max();win=ii[np.isclose(values,mx,atol=1e-13,rtol=1e-12)];return int(win[np.argmin(self.cost[win])])
 def nomination(self,j,o):return int(self.nom[j,o]+1)
 def act(self,j,o,v,y):return int(v if self.keep[j,o,v-1,y] else 0)
 def ticket(self,j):
  focus=self.nomination(0,0)-1;L=self.L[j];W=L*self.w[:,None];J=W.T@(self.rf[:,focus]@E3)
  if j==WHOLE+focus:
   den=K+int(self.y0 is not None and self.v0-1==focus);J[:9]=(den*J[:9]+W.sum(0)[:9,None]*E3)/(den+1)
  h=J.sum(0);cond=np.divide(J.T,h[:,None],out=np.zeros((3,OO)),where=h[:,None]>0)
  return dict(q=j,focus=focus+1,expected_optional_steps=float(self.cost[j]),a=float(self.score[j]),before=h.tolist(),possible=self.mass[j].tolist(),if_effect=cond.tolist(),would_nominate=[int(v+1) if f>0 else None for v,f in zip(self.nom[j],self.mass[j])])
 def post_fore(self,j,o):
  w=self.w*self.L[j,:,o];w=w/w.sum();rates=self.rf.copy()
  if j>=WHOLE:
   v=j-WHOLE;den=K+int(self.y0 is not None and self.v0-1==v);rates[:,v]=(den*rates[:,v]+np.eye(9)[o])/(den+1)
  return np.einsum('i,ivh->vh',w,rates@E3)
def describe(j):
 if j==0:return 'direct'
 if j>=WHOLE:return 'whole'+str(j-WHOLE+1)
 return 'local'+str((j-1)//3)+'+'+str(LAG[(j-1)%3])

