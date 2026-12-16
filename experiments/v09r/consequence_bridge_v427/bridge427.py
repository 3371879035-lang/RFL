"""Closed historical practice -> rival consequence forecasts -> one prospective, public real trial."""
from archive427 import *
from trial426 import models,forecast_seal,second_forecast,action
from model426 import Forecaster,event,routes,II,JJ
def norm(a,ax=-1):
 return a/a.sum(axis=ax,keepdims=True)
def klabel(z):return np.where(z>0,0,np.where(z<0,1,2))
def feasible(g):
 v=np.zeros(80)
 for b in range(4):
  for e in range(4):
   for r in range(4):v[paircode(b,e,uc(e,r,g)-uc(b,r,g))]=1
 return norm(v)
class Bridge:
 def __init__(self,rf):
  self.rf=rf;rows=[dict(np.load(P27/'fit'/f'bank_{i}.npz')) for i in range(8)]
  raw={k:np.concatenate([r[k] for r in rows]) for k in rows[0]};ids,ix=np.unique(raw['ids'],return_index=True);assert np.array_equal(ids,rf.ids)
  self.g,self.z=raw['goal'][ix],raw['Z'][ix,:8,:];z=raw['Z'][ix,8:,:];comp=raw['comp'][ix,8:,:,:].mean(1);u=(z//16).astype(float).mean(1)-2;assert np.allclose(u,comp[:,:,0]-comp[:,:,1]);self.k=klabel(u);self.f=np.concatenate((u[:,:,None],comp),axis=2)
 def issue(self,e,g,j,q,k4,k5,old):
  rf=self.rf;rr=old['rule'];ix=np.flatnonzero(self.g==g);dd=np.maximum(0,rf.norm[ix]-2*(rf.emb[ix]@e)+e@e);near=np.argpartition(dd,255)[:256];ix=ix[near];ds=dd[near];w=np.exp(-ds/max(1e-9,ds.max()))
  ob=rf.O[ix];v4=ob[:,:4,j]==k4;v5=(ob[:,:4,q]==k5)&(rf.mid[ix,rr]==old['e5']);joint=(v4.sum(1)*v5.sum(1)-(v4&v5).sum(1))/12.;avg=(np.average(joint,weights=w)*256+1)/280.;w*=4*joint+2*avg
  nt=(DU[ob[:,4:,q]]==0).sum(1);t=nt*(nt-1)/12.;w*= (12*t+2*(np.average(t,weights=w)+.001))/14.;w*=w.sum()/(w@w)
  h=rf.H[ix,rr];k=self.k[ix,q];hk=h*3+k;hist=np.bincount((hk[:,None]*80+self.z[ix,:,q].astype(int)).ravel(),weights=np.repeat(w/8.,8),minlength=720).reshape(3,3,80)
  n=hist.sum(-1);pk=norm(n.sum(0)+.5);ck=norm(n+2*pk)
  # Smoothing shares patterns, never allocates probability to impossible physical bit/score combinations.
  gp=norm(hist.sum((0,1))+feasible(g));kp=norm(hist.sum(0)+3*gp);L=norm(hist+3*kp)
  feat=self.f[ix,q];allf=np.average(feat,axis=0,weights=w)
  vals=np.stack([np.bincount(hk,weights=w*f,minlength=9).reshape(3,3) for f in feat.T],axis=-1)
  kf=(vals.sum(0)+2*allf)/(n.sum(0)[:,None]+2);uf=(vals+2*kf)/(n[:,:,None]+2)
  dm={'mix':ck.tolist(),'L':L.tolist(),'U':uf.tolist()}
  return dm
def forecasts(dm,ph):
 # rows: H; columns: later helpful, harmful or unresolved. Witness cells group only public endpoints.
 ck=np.asarray(dm['mix']);L=np.asarray(dm['L']);U=np.asarray(dm['U']);ph=np.asarray(ph);hk=ph[:,None]*ck
 k=hk.sum(0);pred=np.einsum('hk,hkz->kz',hk,L)/k[:,None];return k,pred,hk,L,U
def concise(dm,p,g):
 k,pred,hk,L,U=forecasts(dm,p);u=(hk[:,:,None]*U).sum(0)/k[:,None];codes=np.arange(80);be=codes%16;b,e=be//4,be%4
 masks=[(e&1)>(b&1),(e&1)<(b&1),(e&2)>(b&2),(e&2)<(b&2),(e&g)>(b&g),(e&g)<(b&g),b==e,codes//16>2,codes//16<2]
 return dict(prior_K=k.tolist(),rates=(pred@np.asarray(masks,dtype=float).T).tolist(),future_net_newgoal_lost=u.tolist(),witness_by_K=pred.tolist())
def witness(dm,ph,code):
 k,pred,hk,L,U=forecasts(dm,ph);sig=code//16;Ls=L[:,:,sig*16:sig*16+16].sum(-1);Lz=L[:,:,code];ws=hk*Ls;wz=hk*Lz;ws/=ws.sum();wz/=wz.sum()
 ks=ws.sum(0);kz=wz.sum(0);bf=np.log(max(kz[0],1e-300)/max(kz[1],1e-300))-np.log(max(ks[0],1e-300)/max(ks[1],1e-300))
 win=int(np.argmax(kz));allow=bool(win<2 and kz[win]>.5 and (bf if win==0 else -bf)>=np.log(2))
 us=(ws[:,:,None]*U).sum((0,1));uz=(wz[:,:,None]*U).sum((0,1));delta=float(uz[0]-us[0])
 return dict(after_score=ks.tolist(),after_facts=kz.tolist(),score_mean=us.tolist(),fact_mean=uz.tolist(),log_extra_odds=float(bf),winner=(win if allow else None),delta=(delta if allow else 0.),raw_shift=delta)
def decide(card,dm,a,k6,k7,code,mi,beta):
 kap=mi['kappa'];tie=DU[k6]==DU[k7]==0;s=a['ordinary_sum'];pre=a['full'];base=a['old']
 if not tie:
  assert code is None;vv=dict(full=pre,raw=pre,old_process=pre,score=base,no_process=base,ordinary=s);return dict(value=vv,keep={k:int(v>0) for k,v in vv.items()},paid=0)
 z=code//16-2;old=((kap+2)*pre+z)/(kap+3);direct=((kap+2)*base+z)/(kap+3);p=a['posterior'] if a['winner'] is not None else card['pr']
 f=witness(dm,p,code);m=witness(dm,card['pr'],code);v=dict(full=old+beta*f['delta'],raw=old+f['delta'],old_process=old,score=direct,no_process=direct+beta*m['delta'],ordinary=float(s+z))
 return dict(receipt=code,net=z,bridge=f,masked_process=m,paid=1,value=v,keep={k:int(x>0) for k,x in v.items()})
def world427(i,o):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=821142700000,blind=822142700000);cfg['seed']=42719071;S,lb,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i)
 return cfg,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def public_trial(j,t,tar):
 # Same original controller and legal whole used by Job.tour. Expose its two factual terminal endpoints (not the world seed/latent cause).
 from common414 import combined
 E,r,ep=j.E,j.r,j.ep;h,bn,g=r['h'],r['bn'],r['g'];b=E.play(h,t,ep.menu[bn]);ref=E.ref(h,t);rules=[j.opts[a] for a in j.ps[tar]]
 if len(rules)==1:v=ev.xrun(E,h,t,ep,bn,*rules[0])
 else:v,_=combined(E,h,t,ep,bn,rules)
 net=uc(v['bit'],ref['bit'],g)-uc(b['bit'],ref['bit'],g)
 return [b['sid'],ref['sid'],{tar:v['sid']}],paircode(b['bit'],v['bit'],net)
