"""Independent future consequences, paid decision time and mechanism measurements. No refits."""
from engine442 import *
import csv
def main():
 o=V/'blind';audit=rd(o/'audit.json');fit=rd(V/'fit'/'lock.json');sh=rd(o/'done.json')['shards'];packs=[];qd=[]
 for s in sh:
  i=s['i'];p=o/f'data_{i}.npz';assert dig(p)==s['sha']
  with np.load(p) as z:packs.append({k:z[k] for k in z.files if k!='X'})
  qd.append(np.load(o/f'quarter_issued_{i}.npy'))
 d={k:np.concatenate([s[k] for s in packs]) for k in packs[0]};dose=np.concatenate(qd);N=len(d['rt']);rt,ix,kc=np.unique(d['rt'],return_inverse=True,return_counts=True);M=len(rt);wt=1/kc[ix];rr=np.random.default_rng(4429081);draw=rr.integers(M,size=(2400,M));ar=np.arange(N)[:,None,None];jr=np.arange(2)[None,:,None];kr=np.arange(2)[None,None,:];Y=d['y'].mean(2);inc=d['inc'];base=Y[np.arange(N)[:,None],np.arange(2)[None,:],inc[:,None]];one=np.ones((N,2,2));targets={};means={};labels=['same','changed','balanced']
 def stats(v,mask=1,ci=True):
  x=np.broadcast_to(v,one.shape);w=np.broadcast_to(mask,one.shape).astype('f8');num=(x*w).mean((1,2))*wt;den=w.mean((1,2))*wt
  if den.sum()==0:return None
  mu=float(num.sum()/den.sum())
  if not ci:return mu
  a=np.bincount(ix,weights=num)[draw].sum(1);b=np.bincount(ix,weights=den)[draw].sum(1);ok=b>0;return [mu,*map(float,np.quantile(a[ok]/b[ok],[.025,.975]))]
 def ms(v,mask=1,ci=True):return {s:stats(v,np.asarray(mask)*(one if b==2 else (jr==b)),ci) for b,s in enumerate(labels)}
 route=d['ac'][...,0];cost=d['cost'][...,0];future=Y[np.arange(N)[:,None,None,None],np.arange(2)[None,:,None,None],route];G=future-base[:,:,None,None];area=(1-cost/B)*G
 tau=area[:,:,:,1:5]-area[:,:,:,0:1];swt=(route[:,:,:,1:5]!=route[:,:,:,0:1]).astype(float)
 masks={k:d['sel'][...,j] for j,k in enumerate(METHODS)};masks['quarter']=dose
 primary={};amount={};comp={};bud=[];special={}
 for k,r in masks.items():
  pick=lambda z:z[ar,jr,kr,r];qa=pick(d['q']);pr=pick(d['nom']);ac=pick(route);hd=pick(d['mask']);c=pick(cost);g=pick(G);a=pick(area);fw=Y[ar,jr,hd];hide=future[ar,jr,kr,r]-fw;sw=ac!=hd;v=ac!=inc[:,None,None];amount[k]=dict(q=qa,idx=r,ac=ac,c=c,g=g,a=a)
  primary[k]=dict(steps=ms(c),total_with_source=ms(c+d['ch'][:,None,None],ci=False),future_vs_carry=ms(g),area=ms(a),future_vs_original=ms(g+base[:,:,None]-Y[:,:,0,None],ci=False),shorts=ms((qa>=0)&(qa<4),ci=False),optional_whole=ms(qa>=4,ci=False),q_counts={s:[int(((r[:,b]==j)).sum()) for j in range(6)] for b,s in enumerate(labels[:2])},final_diff_carry=ms(v,ci=False),confirm_changed=ms(sw,ci=False),read_final_vs_hide=ms(hide),veto_count=int((sw&~v).sum()),newly_approved=int((sw&v).sum()))
  for b,s in enumerate(labels[:2]):
   a0=[]
   for c0 in range(129):
    available=c<=c0;z=stats(available*g,jr==b,False);a0.append(z);bud.append([k,s,c0,stats(available,jr==b,False),z])
   assert abs(np.mean(a0[:128])-primary[k]['area'][s][0])<1.e-11
 for k,z in amount.items():
  if k=='learned':continue
  a=amount['learned'];diff=a['g']-z['g'];dw=(a['idx']!=z['idx']);dq=a['q']!=z['q'];da=a['ac']!=z['ac']
  comp['learned_minus_'+k]=dict(area=ms(a['a']-z['a']),future=ms(diff),steps=ms(a['c']-z['c']),different_issued=ms(dq,ci=False),different_action=ms(da,ci=False),raw_help_tie_hurt=[int((diff>0).sum()),int((diff==0).sum()),int((diff<0).sum())])
 pred={k:d['model_scores'][...,j,:] for j,k in enumerate(('learned','mean_only','shuffle'))};pred['legacy']=d['analytic'];metrics={};pcs=d['pieces'];p1=pcs[...,0];po=pcs[...,1];pc=pcs[...,2];hmean=np.asarray(fit['models']['learned']['mean'])
 for k,z in pred.items():
  r=masks[k];idx=r-1;buy=(r>=1)&(r<=4);ip=np.maximum(0,np.minimum(3,idx));pp=z[ar,jr,kr,ip];act=tau[ar,jr,kr,ip];err=z-tau
  metrics[k]=dict(all_options_mean_forecast=ms(z.mean(-1),ci=False),all_options_realized=ms(tau.mean(-1),ci=False),mse=ms((err**2).mean(-1),ci=False),mse_improvement_vs_legacy=ms(((pred['legacy']-tau)**2-err**2).mean(-1)),mse_improvement_vs_mean=ms(((hmean-tau)**2-err**2).mean(-1)),selected_short_forecast=ms(pp,buy),selected_short_actual=ms(act,buy),selected_short_overestimate=ms(pp-act,buy),selected_short_count=int(buy.sum()))
 new=amount['learned'];leg=amount['legacy'];short=(new['idx']>0)&(new['idx']<5);oldshort=(leg['idx']>0)&(leg['idx']<5);newextra=short&~oldshort;oldextra=oldshort&~short
 subs={}
 for name,mask in [('new_only_short',newextra),('old_only_short',oldextra),('both_choose_different_short',short&oldshort&(new['idx']!=leg['idx'])),('all_new_short',short)]:
  subs[name]=dict(cases=int(mask.sum()),root_count=len(set(d['rt'][mask.any((1,2))])),learned_minus_legacy_area=ms(new['a']-leg['a'],mask),learned_minus_ordinary_area=ms(new['a']-amount['ordinary']['a'],mask),future_difference_vs_ordinary=ms(new['g']-amount['ordinary']['g'],mask))
 before=d['first'];same=(before[:,0,:,:2]==before[:,1,:,:2]).all(-1);twins={}
 for k,v in amount.items():
  q=v['q'];sameq=q[:,0]==q[:,1];assert np.all(sameq[same]);short=((q>=0)&(q<4));twins[k]=dict(different_question=int((~sameq).sum()),changed_whether_to_buy_short=int((short[:,0]!=short[:,1]).sum()),different_final=int((v['ac'][:,0]!=v['ac'][:,1]).sum()),when_first_token_and_bill_match=int((~sameq&same).sum()))
 react=dict(common_first_token_and_bill_equal_pairs=int(same.sum()),pairs=N*2,by_method=twins,old_forecaster_trust_after_common=ms(before[...,2]),learned_switch_probability=ms(p1.mean(-1)),empirical_switch_fraction=ms(swt.mean(-1)),switch_brier=ms(((p1-swt)**2).mean(-1)),source_cost=stats(d['ch'][:,None,None]))
 # Is independent full confirmation, not a change in mere confidence, the end of every route?
 sha=V/'budgets.csv'
 with sha.open('x',newline='',encoding='utf8') as f0:
  w=csv.writer(f0);w.writerow(['policy','physical_branch','return_steps','ready','future_net_available']);w.writerows(bud)
 rooms={}
 for k in ('practice','blind'):
  q0=V/k;st=rd(q0/'start.json');en=rd(q0/'done.json');ct=sum((Counter(a['counts']) for a in en['shards']),Counter());rooms[k]=dict(seconds=en['utc']-st['utc'],counts=ct,cases=en['cases'])
 fields=dict(cases=N,roots=M,return_decisions=N*4,independent_future_disturbances_per_condition=48,intervals='paired root bootstrap, 2400 descriptive draws',fit_models={k:{h:v[h] for h in ('best','line','part_roots','feature_rows_fit','epochs_run','seconds','weights','mean')} for k,v in fit['models'].items()},duration=rooms,fit_seconds=fit['seconds'],primary=primary,contrasts=comp,valuation=metrics,subsets=subs,mechanism=react,audit=audit,curve_sha=dig(sha),code=dig(Path(__file__)));wr(V/'result.json',fields);print(enc(dict(roots=M,cases=N,main=comp['learned_minus_ordinary'],rate=primary['learned']['shorts'])),flush=True)
if __name__=='__main__':main()

