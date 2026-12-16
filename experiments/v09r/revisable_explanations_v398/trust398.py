"""Learn how much past factual corrections transfer. Public inputs, squared factual regret; no winner/action teacher."""
import numpy as np
from read398 import W
def box(x):
 x=np.array(x,float).copy();x[:3]=np.clip(x[:3],-2,2);x[3:]=np.clip(x[3:],0,1);return x
def norm(x):return np.sqrt(np.sum(W*x*x))
def features(anc,dest,es,ew,conf,kind,loc):
 a0,a1=conf;return np.r_[1.,norm(dest-anc),norm(es),norm(ew),norm(es-ew),np.sum(W*es*ew),np.mean(abs(es[:3]-ew[:3])),a0,a1,np.mean(anc[3:]*(1-anc[3:])),np.mean(abs(dest[:3]-anc[:3])),np.array([kind==s for s in ('axis','projection','pooled','source')],float),loc]
def fit(X,D,R,const=False):
 # Unconstrained least squares in a linear trust family, followed by projection onto the mixture segment when acting.
 X=np.stack(X);X=X[:,:1] if const else X;D=np.stack(D);R=np.stack(R);mu=X.mean(0);sd=X.std(0)+.15;mu[0]=0;sd[0]=1
 x=(X-mu)/sd;A=(D**2*W).sum(1);ay=(D*R*W).sum(1);reg=np.eye(x.shape[1]);reg[0,0]=1e-6
 be=np.linalg.solve(x.T@(x*A[:,None])+reg,x.T@ay)
 return dict(mu=mu.tolist(),sd=sd.tolist(),coef=be.tolist(),rows=len(X),const=const)
def trust(v,x):
 x=x[:1] if v['const'] else x;return float(np.clip((x-v['mu'])/v['sd']@v['coef'],0.,1.))
def anchor(q):return box(q['base'])
def context(q,name,a,b):
 # geometry has no second answer; swapped is given the reversed answers at both stages of its candidate update, as in A.
 if name=='geometry':es=q['es'];ew=np.zeros(9)
 elif name=='swapped':es,ew=q['sw_s'],q['sw_w']
 elif name=='source':es=q['es'];ew=np.zeros(9)
 else:es=q['es'];ew=q['ew']
 r=q['rules'][name];diff=np.sqrt(np.mean((q['xs']-q['xt'])**2));dist=np.sqrt(np.mean((q['xw']-q['xt'])**2)) if name!='source' else diff
 return features(a,b,es,ew,r['alpha'],r['kind'],[diff,dist])
def train(rows):
 models={}
 for const in [False,True]:
  tag='const' if const else 'cond';aa=[anchor(q) for q,y in rows];ss=[box(q['source']) for q,y in rows]
  xx=[context(q,'source',a,s) for (q,y),a,s in zip(rows,aa,ss)]
  src=fit(xx,[s-a for s,a in zip(ss,aa)],[y-a for (q,y),a in zip(rows,aa)],const);models[tag+'/source']=src
  ps=[a+trust(src,x)*(s-a) for x,s,a in zip(xx,ss,aa)]
  for name in ['usefulness','geometry','swapped']:
   ds=[box(q[name]) for q,y in rows];xw=[context(q,name,p,d) for (q,y),p,d in zip(rows,ps,ds)]
   w=fit(xw,[d-p for d,p in zip(ds,ps)],[y-p for (q,y),p in zip(rows,ps)],const);models[tag+'/'+name]=w
 return models
def act_all(q,md):
 o=dict(base_box=anchor(q),source_box=box(q['source']),split_raw=q['usefulness'],split_box=box(q['usefulness']));lams={};a=o['base_box'];s=o['source_box'];x=context(q,'source',a,s)
 for tag,opts in [('const',[('usefulness','learned_const')]),('cond',[('usefulness','learned_cond'),('geometry','geometry_cond'),('swapped','swapped_cond')])]:
  l=trust(md[tag+'/source'],x);p=a+l*(s-a);o[tag+'_source_only']=p
  for name,nm in opts:
   dest=box(q[name]);v=trust(md[tag+'/'+name],context(q,name,p,dest));o[nm]=p+v*(dest-p);lams[nm]=(l,v)
 return o,lams

