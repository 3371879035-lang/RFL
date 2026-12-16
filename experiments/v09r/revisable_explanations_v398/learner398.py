from pathlib import Path
import sys,gzip,json,copy,hashlib
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'prospective_scope_v397';sys.path.insert(0,str(OLD))
import experiment397c as V
import question_credit397 as QD
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from collections import defaultdict,Counter
K=('U','T');ARMS=('usefulness','discovery','random');WEIGHT=np.r_[np.full(3,1/6),np.full(6,1/12)]
def put(p,v):
 with p.open('x',encoding='utf8') as f:json.dump(v,f,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist())
def j(p):return json.loads(p.read_bytes())
def raw(t):
 B,c,g=[int(t[k]) for k in ('B','c','g')];o=np.array([t[k] for k in ('N','L','R')],int);f=o^c;return np.r_[[V.uof(B,z,g)-V.uof(B,c,g) for z in o],(f&1),(f>>1)].astype('f')
def nr(x,y):return float(np.dot(WEIGHT,(np.asarray(x)-y)**2))
def best(x):return int(np.argmax(np.r_[0.,x[:3]]))
def code(b,v,j):return int((2*b,2*v,2*b+1,2*v+1)[j])
def fold(root):
 z=int(root)*2654435761;z=(z^(z>>16))*2246822519;return (z^(z>>13))%4
def groups(b,v,g):return int(b)*16+int(v)*4+int(g)
def freeze(a):return copy.deepcopy(a.state_dict())
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def loss(a,y):return np.sum((a-y)**2*WEIGHT,axis=-1)
class Prior:
 def __init__(self,s,k,C):
  self.a=V.Agent.restore(s[k+'/inquire'],None,C);self.P=nn.Sequential(nn.Linear(len(self.a.mu),72),nn.SiLU(),nn.Linear(72,4));self.P.load_state_dict(s[k+'/passive'])
 def all(self,xx,b,g):
  b=np.asarray(b,int);g=np.asarray(g,int);x=np.c_[xx,V.one(b)].astype('f');a=self.a;xn=V.tensor((x-a.mu)/a.sd)
  with torch.no_grad():
   pop=V.probs(self.P(xn));rr,rf,q,di,emb=a.net(xn);flip=V.probs(rr+V.tensor(a.bind)[None,None]);ref=V.probs(rf+V.tensor(a.prior_ref));joint=flip*ref[:,None,:,:,None,None]*pop[:,None,:,None,None,None];cond=(flip*ref[:,None,:,:,None,None]*V.UT[g][:,None,:,: ,None,:]).sum((3,5));win=(flip*ref[:,None,:,:,None,None]*(V.UT[g][:,None,:,: ,None,:]>0)).sum((3,5));val=(cond*pop[:,None,:,None]).sum(2);f1=joint[:,:,:,:,:,[1,3]].sum((2,3,5));f2=joint[:,:,:,:,:,[2,3]].sum((2,3,5));emb=emb.numpy()
  I=np.arange(len(b));val[I,b,0]=0;f1[I,b,0]=0;f2[I,b,0]=0;cond[I,b,:,0]=0;win[I,b,:,0]=0
  a0s=[];ff=[];common=(x-a.mu)/a.sd
  for u in range(4):
   def comb(t):return np.stack([t[:,u,0],t[I,b,1],t[:,u,1]],1)
   a0s.append(np.c_[comb(val),comb(f1),comb(f2)].astype('f'));ff.append(np.c_[common,V.one(np.full(len(b),u)),emb[:,u],a0s[-1]].astype('f'))
  prior=np.stack(a0s,1);feat=np.stack(ff,1)
  return feat,prior,dict(b=b,g=g,x=x,emb=emb,pop=pop,cond=cond,win=win,proper=val)
class Head(nn.Module):
 def __init__(self,d):
  super().__init__();self.l=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,9));nn.init.zeros_(self.l[-1].weight);nn.init.zeros_(self.l[-1].bias)
 def forward(self,x,prior):
  t=self.l(x);return torch.cat([prior[:,:3]+t[:,:3],torch.sigmoid(torch.logit(prior[:,3:].clamp(.005,.995))+t[:,3:])],1)
class Archive:
 def __init__(self,rows,prior,seed,C):
  self.P=prior;self.rng=np.random.default_rng(seed);self.C=C;xx=np.stack([v[0][:-4] for v in rows]);b,g,uv=np.array([[t[2],t[3],t[1]] for t in rows]).T;self.oldn=len(rows);lf=[];lp=[]
  for lo in range(0,len(rows),96):
   ids=np.arange(lo,min(lo+96,len(rows)));X,p,_=prior.all(xx[ids],b[ids],g[ids]);sub=uv[ids];lf.extend(X[np.arange(len(ids)),sub]);lp.extend(p[np.arange(len(ids)),sub])
  self.buf=[];self.used=set()
  for t,x,p in zip(rows,lf,lp):
   z,v,b,g,c,B,N,L,R,rt=t;self.add(rt,groups(b,v,g),x,p,raw(dict(B=B,c=c,g=g,N=N,L=L,R=R)))
  fs=np.stack([s[3] for s in self.buf if s[1]<2]);self.mu=fs.mean(0);self.sd=fs.std(0)+.2;torch.manual_seed(seed);self.model=Head(len(self.mu));self.opt=torch.optim.AdamW(self.model.parameters(),lr=.0017,weight_decay=.002);self.hv={};self.fit(C['warm_steps'])
 def add(self,rt,grp,x,p,y):
  key=(int(rt),int(grp))
  if key not in self.used:self.used.add(key);self.buf.append((int(rt),fold(rt),int(grp),np.asarray(x,'f'),np.asarray(p,'f'),np.asarray(y,'f')))
 def predict(self,x,p,st=None):
  shape=p.shape;xs=V.tensor(((x-self.mu)/self.sd).reshape(-1,len(self.mu)));prior=V.tensor(p.reshape(-1,9))
  with torch.no_grad():o=self.model(xs,prior) if st is None else torch.func.functional_call(self.model,st,(xs,prior))
  return o.numpy().reshape(shape)
 def fit(self,steps):
  f=np.array([a[1] for a in self.buf]);gs=np.array([a[2] for a in self.buf]);x=np.stack([a[3] for a in self.buf]);p=np.stack([a[4] for a in self.buf]);y=np.stack([a[5] for a in self.buf]);tr=np.flatnonzero(f<2);xs=V.tensor((x-self.mu)/self.sd);ps=V.tensor(p);ys=V.tensor(y);ls=[]
  for _ in range(steps):
   ix=self.rng.choice(tr,size=self.C['batch']);v=self.model(xs[ix],ps[ix]);l=F.mse_loss(v[:,:3],ys[ix,:3])+.5*F.binary_cross_entropy(v[:,3:].clamp(.0001,.9999),ys[ix,3:]);self.opt.zero_grad();l.backward();self.opt.step();ls.append(l.item())
  errs=y-self.predict(x,p);self.hv={}
  for g in np.unique(gs):
   def subset(n):
    ix=np.flatnonzero((gs==g)&(f==n));ix=ix if len(ix)<=320 else np.sort(self.rng.choice(ix,320,replace=False));return x[ix],errs[ix]
   self.hv[int(g)]=(subset(2),subset(3))
  return dict(records=len(f),ordinary_train=len(tr),cal=int((f==2).sum()),ranking=int((f==3).sum()),updates=steps,loss=float(np.mean(ls)))
def recipe(group,kind='base',**kw):return dict(group=int(group),kind=kind,cut=-1,mid=0.,sense=1,vec=None,s=np.zeros(9),w=np.zeros(9),alpha=[0.,0.],merit=0.,**{})|kw
def output(r,x):
 x=np.asarray(x);use=x.ndim==1;X=x[None,:] if use else x
 if r['cut']==-1:out=np.broadcast_to(r['s'],(len(X),9))
 else:
  value=X[:,r['cut']] if r['cut']>=0 else np.einsum('ij,j->i',X,np.asarray(r['vec']));side=(value-r['mid'])*r['sense']>=0;out=np.where(side[:,None],r['w'],r['s'])
 return out[0] if use else out
def revise(archive,grp,xs,es,xw,ew,mode='split'):
 # No recipient features/IDs/terminal enter this function. Calibration & ranking folds do not train the factual trunk.
 z=recipe(grp);store=archive.hv.get(int(grp))
 if store is None:return z
 (J,E),(R,H)=store
 if not len(J) or not len(R):return z
 def dot(A,e):return np.einsum('ij,j->i',A,e*WEIGHT)
 def fit_flat(e):
  d=float(np.dot(e*WEIGHT,e));alpha=float(np.clip(dot(E,e).sum()/(1+len(E)*d),0,1));gain=float(2*alpha*dot(H,e).sum()-len(H)*alpha**2*d)
  return (gain/len(H),alpha,e*alpha)
 def add_flat(v,kind):
  nonlocal z
  s,a,c=fit_flat(v)
  if s>z['merit']:z=recipe(grp,kind,alpha=[a,a],s=c,w=c,merit=s)
 add_flat(es,'source')
 if mode=='source':return z
 if mode!='geometry':add_flat((es+ew)/2,'pooled')
 if mode=='pool':return z
 ew=np.zeros_like(es) if mode=='geometry' else ew
 # Candidate direction genuinely changes when local residual contrast changes.
 contrast=ew-es;align=dot(E,contrast);scale=J.std(0)+.25;std=(J-J.mean(0))/scale
 proj=(std.T@(align-align.mean()))/scale;proj=proj/(np.linalg.norm(proj)+1e-12);aug=lambda a:np.concatenate([np.asarray(a),np.asarray(a@proj)[...,None]],-1)
 s,w,jv,rv=map(aug,(xs,xw,J,R));different=np.flatnonzero(np.abs(s-w)>1e-5)
 if not len(different):return z
 d=different;mid=(s[d]+w[d])/2;sg=np.sign(w[d]-s[d]);wj=((jv[:,d]-mid)*sg>=0).astype(float);wr=((rv[:,d]-mid)*sg>=0).astype(float)
 ns=len(J)-wj.sum(0);nw=len(J)-ns;ns1=len(R)-wr.sum(0);nw1=len(R)-ns1;d0=float(np.dot(es*WEIGHT,es));d1=float(np.dot(ew*WEIGHT,ew))
 # No winner labels: precision and ranking from prediction of real fact/utility contrasts.
 ej0=dot(E,es);ej1=dot(E,ew);a0=np.clip((ej0.sum()-ej0@wj)/(1+ns*d0),0,1);a1=np.clip((ej1@wj)/(1+nw*d1),0,1)
 h0=dot(H,es);h1=dot(H,ew);gains=(2*a0*(h0.sum()-h0@wr)-ns1*a0*a0*d0+2*a1*(h1@wr)-nw1*a1*a1*d1)/len(H);j0=int(gains.argmax())
 if gains[j0]>z['merit']:
  i=int(d[j0]);learned=(i==len(xs));z=recipe(grp,'projection' if learned else 'axis',cut=-2 if learned else i,mid=float(mid[j0]),sense=float(sg[j0]),vec=proj if learned else None,s=es*a0[j0],w=ew*a1[j0],alpha=[float(a0[j0]),float(a1[j0])],merit=float(gains[j0]))
 return z
class Questions:
 def __init__(self,i,k):
  s=np.load(OLD/'run1/question_credit'/f'{i}_{k}_next.npz');self.init=dict(s);self.hist={name:([],[]) for name in ARMS[:2]};self.lin={}
 def base(self,x):
  t=self.init;return (x-t['mu'])/t['sd']@t['w']+t['mean']
 def scores(self,role,x):
  q=self.base(x) if role=='discovery' else np.zeros(len(x))
  if role in self.lin:
   m,sd,co,mean=self.lin[role];q=q+(x-m)/sd@co+mean
  return q
 def store(self,role,xi,target):
  if role=='random':return
  self.hist[role][0].append(xi);self.hist[role][1].append(float(target-(self.base(xi) if role=='discovery' else 0.)))
 def fit(self):
  for role,(x,y) in self.hist.items():
   if len(y):self.lin[role]=QD.train(x,y)
def warm_rows(i,k,C,st):
 wave=C['archive_wave'];cut=V.js(OLD/'run1'/str(i)/f'{wave:03}_practice'/'witness_actual_and_update.json')['training'][k]['practice']['before'];rows=st['learners'][k+'/practice']['training_rows'][cut:];return rows
def qfeat(prior,fo,tab,h,v,ws,source):
 m=prior.a.message(fo,h,v,source);ix,near,info=V.pickw(prior.a,fo,tab,h,v,ws,m);ys=raw(source)[:3];features=np.array([QD.feat(info,p,ys) for p in ws]);return features,ix

