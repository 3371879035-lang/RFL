from pathlib import Path
import sys, time, hashlib
P28=Path(__file__).resolve().parent;sys.path.insert(0,str(P28.parent/'consequence_bridge_v427'))
from bridge427 import *
from archive425 import fold
from common414 import combined
from raw414 import steps
ZCODE=np.arange(80);SCORE=ZCODE//16;BASEBIT=ZCODE%16//4;ENDBIT=ZCODE%4;STAGES=('adaptive','fixed_target','fixed_contrast','untrained_info','coin')
def normalize(x):return x/x.sum()
class Archive(Bridge):
 def __init__(self,rf):
  super().__init__(rf);ids=[];cost=[]
  for i in range(8):
   with np.load(P22/'practice1'/f'data_{i}.npz') as v:
    s=v['first'].astype(int);cc=v['cost'].mean(1);ar=np.arange(len(cc));ids.extend(v['id']);cost.extend(np.stack((cc[ar,s],cc[ar,1-s]),1))
  roots,ix=np.unique(ids,return_index=True);assert np.array_equal(roots,rf.ids);self.steps=np.asarray(cost)[ix]
 def local(self,e,g,j,q,k4,k5,card,ph):
  rf=self.rf;r=card['rule'];ix=np.flatnonzero(self.g==g);dd=np.maximum(0,rf.norm[ix]-2*(rf.emb[ix]@e)+e@e);near=np.argpartition(dd,255)[:256];ix=ix[near];ds=dd[near];w=np.exp(-ds/max(1e-9,ds.max()))
  ob=rf.O[ix];a=ob[:,:4,j]==k4;b=(ob[:,:4,q]==k5)&(rf.mid[ix,r]==card['e5']);comp=(a.sum(1)*b.sum(1)-(a&b).sum(1))/12;w*=4*comp+2*((np.average(comp,weights=w)*256+1)/280)
  nt=(DU[ob[:,4:,q]]==0).sum(1);t=nt*(nt-1)/12;w*=(12*t+2*(np.average(t,weights=w)+.001))/14;w=normalize(w)
  h=rf.H[ix,r];ph=np.array(ph);wm=np.zeros_like(w);n=len(w)
  for h0 in range(3):
   v=w*(h==h0);wm+=ph[h0]*(normalize(v) if v.sum() else w)
  ww=normalize(wm);eff=1/(ww@ww);y=self.k[ix,q];ww=ww*eff;ng=np.bincount(y,weights=ww,minlength=3);pk=normalize(ng+.5);wk=np.array([normalize(ww*(y==k)+2*ww/eff) for k in range(3)])
  zz=self.z[ix][:,:,[q,1-q]].astype(int);return Local(zz,wk,pk,wk@self.f[ix,q],normalize(ww)@self.steps[ix][:,[q,1-q]],g,normalize(ww))
class Local:
 def __init__(self,codes,wk,pk,u,cost,g,ww):
  self.z=codes;self.wk=wk;self.pk=pk;self.u=u;self.cost=cost;self.eta=.04
  self.l=[];self.global_l=[]
  for d in range(2):
   cc=codes[:,:,d].ravel();glob=.99*np.bincount(cc,weights=np.repeat(ww/8,8),minlength=80)+.01*feasible(g);l=np.stack([np.bincount(cc,weights=np.repeat(v/8,8),minlength=80) for v in wk]);self.global_l.append(glob);self.l.append((1-self.eta)*l+self.eta*glob)
  self.l=np.asarray(self.l);self.cache={};self.gain=np.array([expected_per_base(pk,l) for l in self.l]);self.features=np.column_stack((np.ones(4),40*self.gain[0]/cost[0],40*self.gain[1]/cost[1]))
 def second(self,d,z):
  key=(d,z)
  if key in self.cache:return self.cache[key]
  # Joint histogram over 8*7 distinct, actually run perturbations on that same historical root.
  hit=self.z[:,:,d]==z;count=(hit.sum(1)[:,None]-hit)/56.;codes=self.z[:,:,0].ravel()
  joint=np.array([np.bincount(codes,weights=(v[:,None]*count).ravel(),minlength=80) for v in self.wk]);joint=(1-self.eta)*joint+self.eta*self.global_l[d][z]*self.global_l[0][None,:]
  l=joint/self.l[d,:,z,None];assert np.allclose(l.sum(1),1);self.cache[key]=l;return l
def expected_per_base(pk,l):
 joint=(pk[:,None]*l).reshape(3,5,4,4);obs=joint.sum(0);bs=joint.sum(-1,keepdims=True);obsbs=obs.sum(-1,keepdims=True)
 ratio=np.ones_like(joint);np.divide(joint*obsbs,bs*obs[None,:,:,:],out=ratio,where=joint>0);v=(joint*np.log(ratio)).sum((0,1,3));den=obs.sum((0,2));return np.maximum(0,v/den)
def ledger(pk,l,z,u):
 b=z%16//4;s=z//16;tt=l.reshape(3,5,4,4)
 # Same observed scene and same score before attributing any residual change to the tested action.
 pb=normalize(pk*tt[:,:,b,:].sum((1,2)));ps=normalize(pk*tt[:,s,b,:].sum(-1));pf=normalize(pk*l[:,z]);shift=float((pf-ps)@u[:,0]);bf=float(np.log((pf[0]/pf[1])/(ps[0]/ps[1])))
 return dict(before=pk.tolist(),base=pb.tolist(),score_base=ps.tolist(),full=pf.tolist(),specific_log_odds=bf,shift=shift,net=int(s)-2,code=int(z))
def policy_choices(loc,sel,coin):
 x=loc.features;pred=(x[:,1:]-np.array(sel['mean']))/np.array(sel['scale'])@np.array(sel['weights'])+sel['bias'];return dict(adaptive=(pred<0).astype(int).tolist(),fixed_target=[0]*4,fixed_contrast=[1]*4,untrained_info=(x[:,2]>x[:,1]).astype(int).tolist(),coin=[coin%2]*4),pred.tolist()
def after8(loc,d,z):
 a=ledger(loc.pk,loc.l[d],z,loc.u);l9=loc.second(d,z);return a,l9
def result9(a,l9,z9,loc,d,old,mi,beta):
 b=ledger(np.asarray(a['full']),l9,z9,loc.u);kap=mi['kappa'];m2=old['full'];n=1+int(d==0);z8target=a['net'] if d==0 else 0
 direct=((kap+2)*m2+z8target+b['net'])/(kap+2+n);shift=a['shift']+b['shift'];vv=direct+beta*shift;bf=a['specific_log_odds']+b['specific_log_odds'];w=int(np.argmax(b['full']));strong=w if w<2 and b['full'][w]>.5 and ((1 if w==0 else -1)*bf>=np.log(2)) else None
 return dict(probe=d,r8=a,r9=b,direct=direct,shift=shift,value=vv,full=int(vv>0),masked=int(direct>0),unshrunk=int(direct+shift>0),ordinary=int(old['ordinary_sum']+z8target+b['net']>0),strong=strong,lr_action=bf)
def world428(i,o):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=841142800000,blind=842142800000);cfg['seed']=42814671;S,lb,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i)
 return cfg,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def original(j,t):
 E,r,ep=j.E,j.r,j.ep;h,bn=r['h'],r['bn'];b=E.play(h,t,ep.menu[bn]);ref=E.ref(h,t);return b,ref
def intervene(j,t,tar,b,ref):
 E,r,ep=j.E,j.r,j.ep;h,bn,g=r['h'],r['bn'],r['g'];rules=[j.opts[a] for a in j.ps[tar]]
 if len(rules)==1:v=ev.xrun(E,h,t,ep,bn,*rules[0])
 else:v,_=combined(E,h,t,ep,bn,rules)
 z=paircode(b['bit'],v['bit'],uc(v['bit'],ref['bit'],g)-uc(b['bit'],ref['bit'],g));return int(v['sid']),z
