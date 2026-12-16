"""Change only the question selector. The actual policy that reads practice and makes the final decision is V428."""
from pathlib import Path
import sys
sys.setrecursionlimit(max(3000,sys.getrecursionlimit()))
P29=Path(__file__).resolve().parent
sys.path.insert(0,str(P29.parent/'action_specific_inquiry_v428'))
from model428 import *
PAIR_I,PAIR_J=np.where(~np.eye(8,dtype=bool))
METHODS=('adaptive','omit_target_value','raw_rehearsal','info428','fixed_target','fixed_contrast','coin')
FIELDS=('gain','keep','add_vs_confirmation','drop_vs_confirmation','help','harm','two_support','two_oppose','unresolved_switch')
def rlibrary():
 rf=Forecaster();B=loadall()[0];root=P25/'practice1';records=[];hist=read(P29/'practice'/'archives.json');assert hist['complete']
 for i in range(8):
  z,x=loadpart(root,P25/'trace1',i);f=P29/'practice'/f'rehearse_{i}.npz';assert sha(f)==hist['workers'][i]['sha']
  with np.load(f) as a:g,ids,Z=(a[n] for n in ('goal','ids','Z'))
  assert np.array_equal(ids,z['id']);O,Y,X=canonical(z,x);assert np.array_equal(Z.astype(int)//16-2,Y)
  E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc'])
  H=[];mid=[]
  for r in rf.rules:
   xx=X[:,:,r['q']];H.append(fingerprint(xx[:,:4],r));mid.append(event(xx[:,4:8],r))
  records.append((ids,E,g,O[:,4:12],np.stack(H,1),np.stack(mid,1),Z[:,:8],np.stack([Y[:,8:16].mean(1),Y[:,16:24].mean(1)],axis=2)))
 raw=dict(zip(('ids','emb','goal','O','H','mid','z','y'),map(np.concatenate,zip(*records))));roots,ix=np.unique(raw['ids'],return_index=True);assert not np.intersect1d(roots,rf.ids).size
 cs=np.unique(np.concatenate([np.load(P23/'practice1'/f'data_{i}.npz')['id'] for i in range(8)]));assert not np.intersect1d(roots,cs).size and not np.intersect1d(rf.ids,cs).size
 f=P29/'practice'/'rehearsal.npz';np.savez_compressed(f,**{k:v[ix] for k,v in raw.items()});dump(P29/'practice'/'bank.json',dict(roots=len(roots),archive_counts=[len(rf.ids),len(roots),len(cs)],intersections=0,sha=sha(f),raw_archive=sha(P29/'practice'/'archives.json')))
def unit_columns(x):
 # Impossible receipt columns are never issued; keep zero mass there.
 den=x.sum(axis=0,keepdims=True);return np.divide(x,den,out=np.zeros_like(x),where=den>0)
def shifts(mass,u):
 # Marginalise only the intervened action's endpoint, keeping score and original outcome.
 a=unit_columns(mass);mb=mass.reshape(3,-1,5,4,4).sum(axis=-1,keepdims=True);pb=unit_columns(mb);bb=np.broadcast_to(pb,(*mb.shape[:-1],4)).reshape(a.shape);return np.einsum('i,i...->...',u,a-bb)
def confirm_only(loc,old,mi,beta,z9):
 a=ledger(loc.pk,loc.l[0],z9,loc.u);kap=mi['kappa'];v=((kap+2)*old['full']+a['net'])/(kap+3)+beta*a['shift'];return dict(value=v,keep=int(v>0))
def decisions(loc,old,mi,beta):
 # Tables forecast the frozen update, not the current task outcomes. Independent t8 and t9 perturbation indices within each archive root.
 z=loc.z;p=loc.pk;u=loc.u[:,0];eta=loc.eta;kap=mi['kappa'];ref=(kap+2)*old['full'];sc=SCORE-2
 keep0=( (ref+sc)/(kap+3)+beta*shifts(p[:,None]*loc.l[0],u)>0).astype(np.int8)
 acts=[]
 for d in (0,1):
  pair=(z[:,PAIR_I,d]*80+z[:,PAIR_J,0]).ravel();joint=np.stack([np.bincount(pair,weights=np.repeat(w/56.,56),minlength=6400).reshape(80,80) for w in loc.wk]);joint=(1-eta)*joint+eta*np.outer(loc.global_l[d],loc.global_l[0])[None,:,:]
  assert np.allclose(joint.sum(2),loc.l[d]);dd=shifts(p[:,None,None]*joint,u)+shifts(p[:,None]*loc.l[d],u)[:,None]
  V=(ref+sc[None,:]+(sc[:,None] if not d else 0))/(kap+3+int(d==0))+beta*dd;A=(V>0).astype(np.int8)
  # The old reader uses exact >0. Reproduce its scalar rule at machine-precision ties.
  valid=(joint.sum(0)>0)&(np.abs(V)<1e-12)
  for s8,s9 in zip(*np.where(valid)):
   aa,L=after8(loc,d,int(s8));A[s8,s9]=result9(aa,L,int(s9),loc,d,old,mi,beta)['full']
  acts.append(A)
 v0=(ref+sc)/(kap+3)+beta*shifts(p[:,None]*loc.l[0],u)
 for s in np.flatnonzero((np.abs(v0)<1e-12)&(loc.l[0].sum(0)>0)):keep0[s]=confirm_only(loc,old,mi,beta,int(s))['keep']
 return np.array(acts),keep0
class Rehearsal:
 def __init__(self):
  p=P29/'practice'/'rehearsal.npz';assert sha(p)==read(P29/'practice'/'bank.json')['sha'];self.__dict__.update(dict(np.load(p)));self.norm=np.sum(self.emb**2,1)
 def match(self,e,g,j,q,k4,k5,c,ph):
  ix=np.flatnonzero(self.goal==g);dist=np.maximum(0,self.norm[ix]-2*self.emb[ix]@e+e@e);near=np.argpartition(dist,127)[:128];ix=ix[near];ds=dist[near];w=np.exp(-ds/max(1e-9,ds.max()));a=self.O[ix,:4,j]==k4;b=(self.O[ix,:4,q]==k5)&(self.mid[ix,c['rule']]==c['e5']);joint=(a.sum(1)*b.sum(1)-(a&b).sum(1))/12;w*=4*joint+2*((np.average(joint,weights=w)*128+1)/152)
  nz=(DU[self.O[ix,4:,q]]==0).sum(1);tt=nz*(nz-1)/12;w*=(12*tt+2*(np.average(tt,weights=w)+.001))/14;w=normalize(w);hh=self.H[ix,c['rule']];v=np.zeros_like(w)
  for h in range(3):
   x=w*(hh==h);v+=ph[h]*(normalize(x) if x.sum() else w)
  return ix,normalize(v)
 def predict(self,desc,ph,acts,keep0):
  e,g,j,q,k4,k5,c=desc;ix,w=self.match(e,g,j,q,k4,k5,c,ph);n=1/(w@w);xs=self.z[ix][:,:,[q,1-q]].astype(int);yb=self.y[ix,q];y=yb.mean(1)[:,None]
  tar=xs[:,PAIR_I,0];alt=xs[:,PAIR_I,1];z9=xs[:,PAIR_J,0];b8=tar%16//4;assert np.array_equal(b8,alt%16//4);a0=keep0[z9];wmat=np.broadcast_to(w[:,None]/56,b8.shape)
  def agg(v):
   wv=wmat*v;z=np.bincount(b8.ravel(),weights=wv.ravel(),minlength=4);return (z+(2/n)*wv.sum())/(mass+2/n)
  mass=np.bincount(b8.ravel(),weights=wmat.ravel(),minlength=4);m=[];paths=[]
  for d,z8 in enumerate((tar,alt)):
   ad=acts[d,z8,z9];dv=ad-a0;dz=dv*y;h1=dv*yb[:,0,None];h2=dv*yb[:,1,None];both=(h1>0)&(h2>0);opp=(h1<0)&(h2<0);vv=[dz,ad,dv>0,dv<0,np.maximum(dz,0),np.maximum(-dz,0),both,opp,(dv!=0)&~both&~opp];m.append(np.array([agg(x) for x in vv]).T);paths.append(ad)
  assert np.allclose(np.array(m)[:,:,0],np.array(m)[:,:,4]-np.array(m)[:,:,5])
  return dict(raw=np.stack(m,1).tolist(),base_mass=mass.tolist(),effective_historical_roots=float(n),conditional_target_plus=agg(tar//16>2).tolist(),conditional_target_minus=agg(tar//16<2).tolist(),paths_decide_differently=agg(paths[0]!=paths[1]).tolist(),historical_roots=len(ix),unique_pairs_per_root=56)
def calibrate(raw,cal):
 x=np.array(raw)[:,:,0];Z=(x-np.array(cal['mean']))/np.array(cal['scale']);return x+cal['bias']+Z@np.array(cal['correction'])
def card429(loc,desc,ph,old,mi,fit,R,coin):
 oldch,oldpred=policy_choices(loc,fit['info428'],coin);A,k0=decisions(loc,old,mi,fit['beta']);op=R.predict(desc,ph,A,k0);raw=np.asarray(op['raw'])[:,:,0];v=calibrate(op['raw'],fit['opportunity']);ch=dict(adaptive=(v[:,1]>v[:,0]).astype(int).tolist(),omit_target_value=(v[:,1]>0).astype(int).tolist(),raw_rehearsal=(raw[:,1]>raw[:,0]).astype(int).tolist(),info428=oldch['adaptive'],fixed_target=oldch['fixed_target'],fixed_contrast=oldch['fixed_contrast'],coin=oldch['coin'])
 return dict(K=loc.pk.tolist(),values=loc.u.tolist(),L=loc.l.tolist(),exp_steps=loc.cost.tolist(),expected_conditional_info=loc.gain.tolist(),learned_target_minus_contrast=(v[:,0]-v[:,1]).tolist(),old_info_prediction=oldpred,opportunity=op,calibrated_gains=v.tolist(),choose=ch)
def world429(i,o):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=861142900000,blind=862142900000);cfg['seed']=42928731;S,lb,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i)
 return cfg,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
if __name__=='__main__':rlibrary()
