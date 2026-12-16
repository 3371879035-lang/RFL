from copy import copy
from native445b import *
from fit445 import AP
ARMS=('reform','old_question','shared_practice','ordinary_twice','pool','mislinked','force_reform','force_old','force_mask','quarter')
class Models:
 def __init__(self):
  meta=rd(W/'fit'/'lock.json');p=W/'fit'/'moments.npz';assert dig(p)==meta['weights']
  with np.load(p) as d:self.m=dict(d)
 def proposal(self,key,state,co,rules):
  m=self.m;C=co.cc;u=np.zeros((len(co.w),4));u[:,co.v]=(co.R@VAL)*np.array([sg(co.I,int(v)) for v in co.v]);diff=np.stack([u[:,a]-u[:,b] for a,b in AP],axis=1)
  pos=co.w@np.maximum(0,diff);neg=co.w@np.maximum(0,-diff);risk=np.minimum(pos,neg);val=.5*(m[key+'LG'][state]+m[key+'DG'][state]);price=co.wp@C.c;use=val*risk[None,:]/np.maximum(1.,price[:,None]);use[:,risk<=1.e-12]=-np.inf
  seen=set()
  for q in range(24):
   k=descriptor(q,rules)
   if k in seen:use[q]=-np.inf
   seen.add(k)
  qi,j=np.unravel_index(np.argmax(use),use.shape);a,b=AP[j]
  if not co.valid or not float(use[qi,j])>0:return None
  l=m[key+'LB'][state,qi,:,a]-m[key+'LB'][state,qi,:,b];d=m[key+'DB'][state,qi,:,a]-m[key+'DB'][state,qi,:,b]
  return int(qi),j,l/max(np.linalg.norm(l),1.e-12),d/max(np.linalg.norm(d),1.e-12),diff[:,j],np.asarray([use[qi,j],val[qi,j],m[key+'LG'][state,qi,j],m[key+'DG'][state,qi,j],risk[j],price[qi]])
class LearnedSigned(Signed):
 def __init__(self,co,q,atlas,ids,th):
  self.q=q;self.co=co;self.th=th;side=atlas.side[ids,:,q.qi,:].astype('f8');self.cut=float(co.wp@side[:,0::2].mean(1)@th);s=(side[:,1::2]@th>self.cut+1.e-9).astype(int)
  z=(co.cc.B[:,:,q.qi,:]@q.theta>q.cut+1.e-9).astype(int);cell=2*s+z;cnt=np.stack([(cell==j).sum(1) for j in range(4)],1);base=(co.wp@cnt+.25)/9;self.j=(cnt+2*base)/10;self.left=self.j.reshape(-1,2,2).sum(2);self.rp=self.j.reshape(-1,2,2).sum(1);assert np.allclose(self.rp[:,1],q.p)
  self.lp=float(co.wp@atlas.lcost[ids,:,q.qi].mean(1));self.full=q.price;self.sh=np.stack([co.plus@self.left,co.minus@self.left]);self.jh=np.stack([co.plus@self.j,co.minus@self.j])
def build(md,key,st,co,rules,atlas,ids,normal,cz,pol,old):
 prop=md.proposal(key,st,co,rules)
 if prop is None:return old,False,np.zeros(6)
 qi,j,l,d,delta,info=prop;c=copy(co);c.ab=list(AP[j]);c.risk=float(info[4]);mm=len(c.wp)
 def by(w):
  v=c.w*np.maximum(0.,w);return (v[:mm]+v[mm:])/v.sum()
 c.plus=by(delta);c.minus=by(-delta);ct=float(c.wp@c.cc.mean[:,qi,:]@d);p=c.probabilities(d[None,:],np.asarray([ct]),np.array([qi]))[:,0];q=Question(qi,d,ct,p,info[5]);s=LearnedSigned(c,q,atlas,ids,l);return QuestionRun(c,q,s,normal,cz,pol),True,info
def code(q):return [int(q.q.qi),*q.co.ab]
def changed(a,b):
 return bool(a.q.qi!=b.q.qi or set(a.co.ab)!=set(b.co.ab) or not np.allclose(a.s.th,b.s.th,atol=1e-9) or not np.allclose(a.q.theta,b.q.theta,atol=1e-9))
def field(md,d,src,atlas,ids,hf,ho,f,o1,fsm,co,oq,normal,cz,cp,pol):
 st=fsm[0];rules=src['r'];old=oldq(co,rules,atlas,ids,normal,cz,pol);Q={};infos={};alt={};oldcode=code(old)
 for name,key in [('reform','context'),('pool','pool'),('mislinked','shuffled'),('quarter','quarter')]:
  qr,on,inf=build(md,key,st,co,rules,atlas,ids,normal,cz,pol,old);Q[name]=qr;infos[name]=inf;alt[name]=on
 aa,aaon,_=build(md,'context',1 if st==2 else 2,co,rules,atlas,ids,normal,cz,pol,old)
 q1=Q['reform'];swap=np.array([changed(q1,aa),descriptor(q1.q.qi,rules)!=descriptor(aa.q.qi,rules),set(q1.co.ab)!=set(aa.co.ab),aaon],int)
 Q['old_question']=old
 for k in Q:d.note('proposal',[k,bool(alt.get(k,False)),infos.get(k,np.zeros(6)),Q[k].cert()])
 d.note('maskcert',signature(q1.s.table(2,0.)))
 d.note('history_intervention',[st,1 if st==2 else 2,swap,code(aa)])
 out=[];lev=[];obs=[]
 for name in ARMS:
  if name=='shared_practice':v,_=d.ordinary(name,22,hf,f[0],cp,oq);k=0;sz=[-1,-1]
  elif name=='ordinary_twice':qo,_,_=Splan(ho,o1[0],cp);v,_=d.ordinary(name,22,ho,o1[0],cp,qo);k=0;sz=[-1,-1]
  else:
   if name in ('force_reform','force_old','force_mask'):qr=Q['old_question' if name=='force_old' else 'reform'];how='mask' if name=='force_mask' else 'forced'
   else:qr=Q[name];how='buy'
   v,_,k,sz=d.investigate(name,22,hf,f[0],cp,oq,qr,how)
  out.append(v);lev.append(k);obs.append(sz)
 qq=[Q[k] for k in ('reform','old_question','pool','mislinked','quarter')]
 return dict(field=out,levels=lev,sz=obs,sw=swap,on=[alt[k] for k in ('reform','pool','mislinked','quarter')],question=[code(q) for q in qq],hL=[q.s.sh for q in qq],hJ=[q.s.jh for q in qq],vt=[np.r_[q.u['v'],q.d['v']] for q in qq],info=[infos[k] for k in ('reform','pool','mislinked','quarter')],change=[changed(q,old) for q in qq])

