from copy import copy
from basis446 import *
from genfit446 import pairfeat
class Bank:
 def __init__(self):
  p=BASE/'generator'/'heads.npz';assert dig(p)==rd(BASE/'generator'/'lock.json')['weights']
  with np.load(p) as f:self.a=dict(f)
 def phi(self,E,k):
  if k==2:
   E=E.copy();E[:,2:]=0
  return E
 def weights(self,lab,k,q,E,a,b):
  m=self.a;e0=self.phi(E,k);w=m[lab+'B'][q,:,a]-m[lab+'B'][q,:,b]+e0[a]@m[lab+'U'][k,q,a]-e0[b]@m[lab+'U'][k,q,b]
  return w/m[lab+'scale'][q]
 def make(self,k,E,co,rules,atlas,ids,normal,cz,pol,fallback):
  if not co.valid or (k and not E[0,0]):return fallback
  m=self.a;E=self.phi(E,k);u=np.zeros((len(co.w),4));u[:,co.v]=(co.R@VAL)*np.array([sg(co.I,int(v)) for v in co.v]);diff=np.stack([u[:,a]-u[:,b] for a,b in AP],axis=1)
  pos=co.w@np.maximum(0,diff);neg=co.w@np.maximum(0,-diff);risk=np.minimum(pos,neg);feat=np.stack([pairfeat(E,a,b) for a,b in AP]);G=[m[z+'g'][k]+np.einsum('qjf,jf->qj',m[z+'gate'][k],feat) for z in ('L','D')];g=.5*(G[0]+G[1]);p=co.wp@co.cc.c;util=risk*g/np.maximum(p[:,None],1);util[:,risk<=1e-12]=-np.inf;past=set()
  for qi in range(24):
   d=descriptor(qi,rules)
   if d in past:util[qi]=-np.inf
   past.add(d)
  q,j=np.unravel_index(np.argmax(util),util.shape)
  if not util[q,j]>0:return fallback
  a,b=AP[j];vec=[self.weights(z,k,q,E,a,b) for z in ('L','D')];thl,thd=[v/max(1e-12,np.linalg.norm(v)) for v in vec];c=copy(co);c.ab=[a,b];c.risk=float(risk[j])
  def cond(x):
   v=c.w*np.maximum(0,x);n=len(c.wp);return (v[:n]+v[n:])/v.sum()
  c.plus=cond(diff[:,j]);c.minus=cond(-diff[:,j]);thr=float(c.wp@c.cc.mean[:,q,:]@thd);lik=c.probabilities(thd[None,:],np.array([thr]),np.array([q]))[:,0];qq=Question(q,thd,thr,lik,p[q]);s=LearnedSigned(c,qq,atlas,ids,thl);qr=QuestionRun(c,qq,s,normal,cz,pol)
  return qr,int(k),np.asarray([g[q,j],G[0][q,j],G[1][q,j],risk[j],util[q,j]])
def compact(qr,info):
 u,d=qr.u,qr.d;s=qr.s;p=u['p'];cond=d['p'].reshape(2,2)/p[:,None]
 return np.r_[qr.an[:3], s.lp/B,(s.full-s.lp)/B,qr.co.cp/B,qr.co.h.rho,qr.co.risk, qr.an[3:5],.5*abs(s.jh[0]-s.jh[1]).sum(), .5*abs(s.sh[0]-s.sh[1]).sum(),p[1],cond[:,1],p@np.array([switches(u,d,j)[1] for j in (0,1)]),float(np.ptp(d['v'])>0),float(np.ptp(u['v'])>0),u['p']@u['val'],d['p']@d['val'],*info[:3]]
def same(q,r):
 return (q.q.qi==r.q.qi and np.array_equal(q.co.ab,r.co.ab) and np.allclose(q.q.theta,r.q.theta) and np.allclose(q.s.th,r.s.th))
def probe(d,nm,t,h,I,cp,oq,qr,mask=False):
 # All specialized arms pay for the left prefix. Only an actual left read can determine whether to buy right.
 if not qr.co.valid:
  out,_=d.ordinary(nm,t,h,I,cp,oq);return out,0,[-1,-1]
 s,lc=d.part(t+1,qr,False);bid=qr.pol.second('full0',np.r_[qr.Z[s],lc/B],qr.an[3+s]);more=bid>0;d.note('scout',[nm,s,lc,bool(more),float(bid)]);z=-1
 if more:z,rc=d.part(t+1,qr,True);fee=lc+rc;cell=2*s+z;lev=2
 else:fee=lc;lev=1;cell=s
 tab=qr.s.table(lev,0.) if mask else (qr.d if more else qr.u);plan=private_plan(tab,cell,fee);out,_=d.result(nm,t,I,cp,plan,lev,[s,z]);return out,lev,[s,z]
def cert1(qr,I):
 tab=qr.d;g=np.asarray([sg(I,int(v)) for v in tab['v']])[:,None]*VAL;prob=tab['p_confirmation'];return {'reading_p':tab['p'],'hyp':qr.s.jh,'noms':tab['v'],'pre':tab['pre'],'ab':qr.co.ab,'effect_p':np.stack([(prob*(g==h)).sum(1) for h in range(-2,3)],axis=1),'mean':(prob*g).sum(1),'pkeep':(prob*tab['keep']).sum(1)}
def open_pair(d,src,atlas,cc,ids,h,I,pol):
 cz,cp=d.get(12,COMMON);hh=h.read(COMMON,cz);co=Composer(hh,I,cp,cc);oq,_,normal=Splan(hh,I,cp);qr=oldq(co,src['r'],atlas,ids,normal,cz,pol);frozen=cert1(qr,I);d.note('first_signed',[qr.cert(),frozen])
 f,hf,lev,sz=d.investigate('first',12,hh,I,cp,oq,qr,'forced')
 if lev:
  s,z=sz;cell=2*s+z;v=f[2];last=d.wholes[14,fullq(I,v)][0];obs=int(sg(I,v)*VAL[last]);ret=int(f[0]==v);ee=float(frozen['mean'][cell]);pk=float(frozen['pkeep'][cell]);rec=dict(context=dict(inc=I,nominee=v,antagonists=qr.co.ab,actual_process=sz,hypothesis_process_forecasts=qr.s.jh),before_whole=dict(predicted_delta=ee,predicted_p_keep=pk),after_whole=dict(observed_delta=obs,retained=ret));E=memory(rec,frozen['reading_p']);desc=[obs,ee,ret,pk]
 else:E=memory(None,None);desc=None
 d.note('earned_memory',[E,desc]);o,ho=d.ordinary('first_ordinary',12,hh,I,cp,oq);cz,cp=d.get(22,COMMON);hf=hf.read(COMMON,cz);ho=ho.read(COMMON,cz);co=Composer(hf,f[0],cp,cc);oq,_,normal=Splan(hf,f[0],cp);return f,o,hf,ho,E,co,oq,normal,cz,cp

