"""After the frozen main readout: locate the bottleneck and isolate gains from delaying a harmful change. No new training/data."""
from run444 import METH
from fit444 import *
def main():
 d=loadnew('blind',('rt','inc','y','valid','field','routes','ab','vt','s','z'));rt=d['rt'];u,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);w=1/ct[iv];M=len(u);Nn=len(rt);n=np.arange(Nn)[:,None,None];b=np.arange(2)[None,:,None];r=np.arange(2)[None,None,:];v=d['valid'];idx=np.random.default_rng(44422309).integers(M,size=(2400,M))
 F=lambda m:d['field'][...,METH.index(m),:];O=F('ordinary');mainp=F('joined');L=F('only_left');R=F('always_full');rr=d['routes'][...,0];I=d['inc'][:,None,None];Y=d['y'].mean(2);half=[d['y'][:,:,j::2,:].mean(2) for j in (0,1)];alts=np.ones((*v.shape,4),bool)
 def stat(x):
  nu=np.bincount(iv,weights=x.mean((1,2))*w);return [nu.mean(),*np.quantile(nu[idx].mean(1),[.025,.975])]
 for y in half:alts &= y[:,:,None,:]>y[n,b,O[...,0]][...,None]
 def good(ids):return np.take_along_axis(alts,np.asarray(ids)[...,None],axis=-1)[...,0]
 any4=alts.any(-1);a,z=np.moveaxis(d['ab'],-1,0);p=d['vt'][...,0,:];pred=any4&v&np.take_along_axis(alts,p,-1).any(-1);actual=v&(good(L[...,2])|good(R[...,2]));kept=v&(good(L[...,0])|good(R[...,0]));saw=good(mainp[...,0]);only=gains={}
 def both(rp):
  gp=[];ap=[];equal_but_delay=[]
  for y in half:
   base=y[n,b,I];x=y[n,b,rp[...,0]]-base;o=y[n,b,O[...,0]]-base;gp.append(x>o);ap.append((1-rp[...,1]/B)*x>(1-O[...,1]/B)*o);equal_but_delay.append((x==o)&(o<0)&(rp[...,1]>O[...,1]))
  return np.logical_and(*gp),np.logical_and(*ap),np.logical_and(*equal_but_delay)
 gl,al,dl=both(L);gr,ar,dr=both(R);gm,am,dm=both(mainp);area=(al|ar)&v;same=(al&gl)|(ar&gr);delayed=((al&dl)|(ar&dr))&v
 trace=dict(all_visits=int(v.size),all4_identical_48_mean=int(np.broadcast_to(np.ptp(Y,axis=-1)[:,:,None]==0,v.shape).sum()),any_of_four_strict_both_halves=int(any4.sum()),roots_with_any=len(set(rt[any4.any((1,2))])),eligible_with_any=int((any4&v).sum()),either_hypothesis_is_better=int((v&(good(a)|good(z))).sum()),at_least_one_of_six_signed_nominations_could_try_better=int(pred.sum()),actual_left_or_pair_nominated_better=int(actual.sum()),actual_left_or_pair_kept_better=int(kept.sum()),main_kept_better=int(saw.sum()),stable_area_opportunities=int(area.sum()),area_and_real_future_on_same_route=int((area&same).sum()),area_only_with_identical_negative_consequence_delayed=int((area&~same&delayed).sum()),main_stable_area=int(am.sum()),main_area_and_real=int((am&gm).sum()),main_area_equal_negative_delayed=int((am&dm).sum()))
 def comp(a,bn):
  x=F(a);o=F(bn);xb=Y[n,b,x[...,0]]-Y[n,b,I];ob=Y[n,b,o[...,0]]-Y[n,b,I];g=xb-ob;return dict(area=stat((1-x[...,1]/B)*xb-(1-o[...,1]/B)*ob),future=stat(g),steps=stat(x[...,1]-o[...,1]),final_changed=int((x[...,0]!=o[...,0]).sum()),help_tied_hurt=[int(vv.sum()) for vv in (g>0,g==0,g<0)])
 out=dict(diagnostic='descriptive only; same candidate must beat ordinary on both independent banks of 24; not all true optima',trace=trace,previous_one_bit_minus_same_paid_mask=comp('v443_half','mask_full'),new_joint_minus_previous_one_bit=comp('always_full','v443_half'));wr(N/'where.json',out);print(enc(out),flush=True)
if __name__=='__main__':main()
