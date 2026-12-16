from learner398 import *
from second397v2 import Branch,pbest
from policy397 import FeedbackPolicy
NAMES=('value','ground','random')
def group(b,g):return int(b)*4+int(g)
def worlds(z,b,C,rng):
 n=len(b);order=rng.permutation(n);src,ws,tar=np.split(order,[n//3,2*n//3]);tt=[]
 for aa,ww,zz in zip(np.array_split(src,C['pairs']),np.array_split(ws,C['pairs']),np.array_split(tar,C['pairs'])):
  opts=[]
  for h in aa:
   def eq(q):return q[z['reach'][q]&(b[q]==b[h])&(z['g'][q]==z['g'][h])]
   w,t=eq(ww),eq(zz)
   if z['reach'][h] and len(w) and len(t):opts.append(dict(h=int(h),w=int(rng.choice(w)),t=int(rng.choice(t))))
  if opts:tt.append(dict(options=opts,scheduled=int(rng.integers(len(opts))),coin=float(rng.random()),explore=float(rng.random())))
 return dict(src=src.tolist(),w=ws.tolist(),third=tar.tolist(),tickets=tt)
def getdelta(B,g,acts):
 c=acts[4]['bit'];d=np.full(5,np.nan)
 for a,q in acts.items():d[a]=V.uof(B,q['bit'],g)-V.uof(B,c,g)
 return d
def un(x):return np.where(np.isfinite(x),x,0.)
def top(x):
 return max([4,0,1,2,3],key=lambda a:float(x[a]) if np.isfinite(x[a]) else -np.inf)
def fset(xs,b,st,m,g):
 p=m['p'];o=st['o4'];o5=st['o5'];x=np.r_[xs,V.one(b),V.one(st['did']) if o else np.zeros(4),V.one(st['nat']) if o5 else np.zeros(4),o5 if o5 else np.zeros(10),(np.asarray(o5)-o)[:9] if o5 else np.zeros(9),p,m['value'][:4]-m['value'][5],int(g)==1]
 return x.astype('f')
def wire(a):return 5 if a==4 else int(a)
def openat(f,l,z,b,ids):
 ids=sorted(set(map(int,ids)));return {} if not ids else {h:dict(x=fset(z['x'][h],int(b[h]),f.p[h,int(b[h])],rec,int(z['g'][h])),p=rec) for (h,u),rec in f.predict(l,[(h,int(b[h])) for h in ids]).items()}
def actual(f,z,b,sel):
 r=f.end([(h,int(b[h]),wire(a)) for h,acts in sel.items() for a in acts]);return {h:{a:r[h,int(b[h]),wire(a)] for a in acts} for h,acts in sel.items()}
def view(r,x):
 side=True if r['kind']=='flat' else (float(x@r['vec']) if r['cut']<0 else x[r['cut']])*r['dir']>=r['edge']*r['dir']
 a,val=(r['hi'],r['yhi']) if side else (r['lo'],r['ylo']);return int(a),np.asarray(val)
def rec(l,h,typ='flat',cut=-1,edge=0.,sg=1.,vec=None):
 return dict(kind=typ,cut=int(cut),edge=float(edge),dir=float(sg),vec=vec,lo=top(l),hi=top(h),ylo=l,yhi=h)
class Memory:
 def __init__(self):self.buf={};self.bank={};self.candidates=defaultdict(list)
 def add(self,rt,b,g,x,d):
  assert np.isfinite(d).all()
  if rt not in self.buf:self.buf[rt]=(group(b,g),fold(rt),x.copy(),d.copy())
 def prepare(self):
  self.bank={}
  gs=set(p[0] for p in self.buf.values())
  for g in gs:
   ar=[q for q in self.buf.values() if q[0]==g];n=len(ar[0][2])
   def get(ix):
    vals=[q for q in ar if (q[1]<2)==ix];return (np.stack([q[2] for q in vals]),np.stack([q[3] for q in vals])) if vals else (np.empty((0,n)),np.empty((0,5)))
   self.bank[g]=(get(True),get(False))
 def synth(self,g,xs,ys,xw,yw):
  tb,rr=self.bank.get(g,((np.empty((0,len(xs))),np.empty((0,5))),(np.empty((0,len(xs))),np.empty((0,5)))));X,Y=tb;E,H=rr
  # Three virtual units of HISTORICAL mean, one contribution per actually measured current condition; no label for an untried action.
  def pred(n,total,known,ct):return (3*total/(np.expand_dims(n,-1)+2)+known)/(3+ct)
  ms=np.isfinite(ys);mw=np.isfinite(yw);fy=pred(len(Y),Y.sum(0),un(ys)+un(yw),ms.astype(float)+mw);flat=rec(fy,fy);glo=flat;forced=flat
  if not len(E):return flat,flat,flat
  con=np.where(mw&ms,un(yw)-un(ys),0.);dirt=Y@con if len(Y) else np.zeros(0);mu=X.mean(0) if len(Y) else np.zeros(len(xs));sd=X.std(0)+.3 if len(Y) else np.ones(len(xs));vec=(((X-mu)/sd).T@(dirt-dirt.mean()))/sd if len(Y) else np.zeros(len(xs));vec/=np.linalg.norm(vec)+1e-12
  aug=lambda v:np.concatenate([v,np.asarray(v@vec)[...,None]],axis=-1);sv,wv,xx,xxe=map(aug,(xs,xw,X,E));ix=np.flatnonzero(np.abs(sv-wv)>1e-6)
  if not len(ix):return flat,flat,flat
  mid=(sv[ix]+wv[ix])*.5;sg=np.sign(wv[ix]-sv[ix]);ww=((xx[:,ix]-mid)*sg>=0).astype(float);we=((xxe[:,ix]-mid)*sg>=0).astype(float);tot=ww.T@Y;hi=pred(ww.sum(0),tot,un(yw),mw);lo=pred(len(Y)-ww.sum(0),Y.sum(0)-tot,un(ys),ms);ord0=np.array([4,0,1,2,3]);al=ord0[np.argmax(lo[:,ord0],1)];ah=ord0[np.argmax(hi[:,ord0],1)];score=((1-we)*H[:,al]+we*H[:,ah]).sum(0)
  # Tie breaker is the factual prediction error for the entire menu, not the number of changed commands.
  l0=((H[:,None,:]-lo[None])**2).mean(-1);l1=((H[:,None,:]-hi[None])**2).mean(-1);mse=((1-we)*l0+we*l1).mean(0);gflat=H[:,flat['hi']].sum();err=float(np.square(H-fy).mean())
  def make(j0):
   ii=ix[j0];return rec(lo[j0],hi[j0],'projection' if ii==len(xs) else 'axis',-2 if ii==len(xs) else ii,mid[j0],sg[j0],vec if ii==len(xs) else None)
  ii=int(np.lexsort((mse*-1,score))[-1])
  if score[ii]>gflat or (score[ii]==gflat and mse[ii]<err):glo=make(ii)
  pos=np.flatnonzero(al!=ah)
  if len(pos):
   j0=pos[np.lexsort((-mse[pos],score[pos]))[-1]];forced=make(int(j0))
  else:forced=glo
  return glo,flat,forced
class Question:
 def __init__(self):self.x=[];self.y=[];self.w=None
 def score(self,X):
  if self.w is None:return np.zeros(len(X))
  m,s,w,b=self.w;return (X-m)/s@w+b
 def add(self,x,y):self.x.append(x);self.y.append(y)
 def fit(self):
  if self.y:self.w=QD.train(self.x,self.y)
def qfeatures(P,other,B,c,ys,partial,nat,g,exp):
 feats=[];p=P['p'];vals=P['value'];known=P['conditional'][:,c,B]
 for a in range(4):
  feats.append(np.r_[vals[a]-vals[5],known[a]-known[5],other[a],ys[a],p,float(nat==a),float(g==1),V.one(a),np.nan_to_num(partial),np.isfinite(partial),float(exp==a),float(c&g!=0)])
 return np.asarray(feats)

