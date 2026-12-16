from trial443 import *
from learn443 import loadz,pred
import csv
def main():
 audit=rd(H/'blind'/'audit.json');d=loadz('blind');lk=rd(H/'fit'/'lock.json');N=len(d['rt']);uid,iv,ct=np.unique(d['rt'],return_inverse=True,return_counts=True);M=len(uid);w=1/ct[iv];rs=np.random.default_rng(44302631);rng=rs.integers(M,size=(2200,M));space=(N,2,2);ar=np.arange(N)[:,None,None];br=np.arange(2)[None,:,None];rep=np.arange(2)[None,None,:];nm=('same','changed','balanced');I=d['inc'][:,None,None];Y=d['y'].mean(2);G=Y[ar,br,I];A=d['field'];valid=d['valid'];gi=lk['full']['selected']['gi'];qmod=lk['quarter']['selected'];gq=qmod['gi'];qb=(pred(d['x'][...,gq,:],qmod)>0)&valid;extra=np.where(qb[...,None],d['variants'][...,gq,:],d['O']);data={m:A[...,j,:] for j,m in enumerate(METHODS)};data['quarter_shadow']=extra
 def stat(x,mask=1,ci=True):
  xx=np.broadcast_to(x,space);mm=np.broadcast_to(mask,space);num=np.bincount(iv,weights=(xx*mm).mean((1,2))*w);dn=np.bincount(iv,weights=mm.mean((1,2))*w)
  if dn.sum()==0:return None
  mu=float(num.sum()/dn.sum())
  if not ci:return mu
  de=dn[rng].sum(1);k=de>0;return [mu,*np.quantile(num[rng].sum(1)[k]/de[k],[.025,.975]).tolist()]
 def Bstat(x,mask=1,ci=True):return {s:stat(x,np.asarray(mask)*(1 if j==2 else br==j),ci) for j,s in enumerate(nm)}
 bmask={'learned':d['gate'][...,0]>0,'raw_gate':d['gate'][...,1]>0,'forced':valid,'forced_raw':valid,'mask':valid,'yoked':valid,'quarter_shadow':qb}
 Gs={};As={};out={};lines=[]
 for m,r in data.items():
  ac,c,v,un=np.moveaxis(r,-1,0);g=Y[ar,br,ac]-G;av=(1-c/B)*g;last=Y[ar,br,ac]-Y[ar,br,un];Gs[m]=g;As[m]=av
  out[m]=dict(paid_steps=Bstat(c),total_including_source=Bstat(c+d['ch'][:,None,None],ci=False),whole_future=Bstat(g),area128=Bstat(av),paired_purchase=Bstat(bmask.get(m,False),ci=False),ninvest=int(np.broadcast_to(bmask.get(m,False),space).sum()),reading_whole_vs_hide=Bstat(last),changed_by_independent_whole=int((ac!=un).sum()),kept_new_after_initial_no=int(((ac!=un)&(ac!=I)).sum()),veto=int(((ac!=un)&(ac==I)).sum()),different_from_carry=int((ac!=I).sum()))
  if m=='v442':out[m]['single_short_fraction']=Bstat((d['legacyq']>=0)&(d['legacyq']<4),ci=False)
  for b in range(2):
   curve=[]
   for h in range(129):
    p=c<=h;value=stat(p*g,br==b,False);curve.append(value);lines.append([m,nm[b],h,stat(p,br==b,False),value])
   assert abs(np.mean(curve[:128])-out[m]['area128'][nm[b]][0])<1.e-10
 comps={}
 def compare(a,b,mask=1):
  u=data[a];v=data[b];g=Gs[a]-Gs[b];c=u[...,1]-v[...,1];m=np.broadcast_to(mask,space).astype(bool)
  return dict(area=Bstat(As[a]-As[b],mask),future=Bstat(g,mask),steps=Bstat(c,mask),n=int(m.sum()),different_nom=int(((u[...,2]!=v[...,2])&m).sum()),different_final=int(((u[...,0]!=v[...,0])&m).sum()),future_help_tie_hurt=[int((k&m).sum()) for k in (g>0,g==0,g<0)],tied_future_more_steps=int(((g==0)&(c>0)&m).sum()))
 for a,b in [('learned','ordinary'),('learned','ordinary442'),('learned','v442'),('learned','raw_gate'),('learned','quarter_shadow'),('ordinary','ordinary442'),('forced','ordinary'),('forced','mask'),('forced_raw','mask'),('forced','forced_raw'),('forced','yoked'),('forced','whole_again'),('forced','v442'),('quarter_shadow','ordinary')]:comps[a+'__'+b]=compare(a,b)
 comp_buy=compare('forced','ordinary',bmask['learned']);valids=int(valid.sum());q=d['code'][...,0].astype(int);z=d['z'];plus=d['ab'][...,0];minus=d['ab'][...,1]
 diff=Y[ar,br,plus]-Y[ar,br,minus];hs=d['hyp'];posp=np.where(z==1,hs[...,0],1-hs[...,0]);negp=np.where(z==1,hs[...,1],1-hs[...,1]);signed=np.log(posp/negp);halves=[d['y'][:,:,j::2,:].mean(2) for j in (0,1)];two=[y[ar,br,plus]-y[ar,br,minus] for y in halves];agree=(two[0]*two[1]>0)&valid
 sm=(d['common'][:,0,:,:2]==d['common'][:,1,:,:2]).all(-1);both=valid[:,0]&valid[:,1];pqs=d['code'][:,0];qns=d['code'][:,1];eq=np.isclose(pqs,qns,rtol=0,atol=1.e-8).all(-1);assert np.all(eq[sm&both]);opposite=sm&both&(d['z'][:,0]!=d['z'][:,1]);nv=d['table_v'][...,gi,:];actsame=d['variants'][:,0,:,gi,2]!=d['variants'][:,1,:,gi,2];sw0=nv[...,0]!=nv[...,1]
 # Compare each independent consequence with an actual prospective probability/bet for each challenger against I.
 order=np.stack([np.asarray([v for v in range(4) if v!=i]) for i in d['inc']]);tr=Y[ar,br,order[:,None,:]]-G
 ed=((d['mu']-tr[:,:,None,None,:])**2).mean(-1);perf={}
 for j,g in enumerate(GAM):
  perf[str(g)]=dict(advantage_over_mask_in_terminal_log_score=Bstat(d['loss'][...,1]-d['loss'][...,j],valid),mse_reduction_on_new_outcomes=Bstat(ed[...,1]-ed[...,j],valid),readings_change_nom=int(((d['table_v'][...,j,0]!=d['table_v'][...,j,1])&valid).sum()),same_nom_but_changed_confirm_rule=int(((d['table_v'][...,j,0]==d['table_v'][...,j,1])&(d['table_action_gap'][...,j]>0)&valid).sum()),terminal_nll=Bstat(d['loss'][...,j],valid,False))
 tests=dict(valid=valids,unresolved=int(valid.size-valids),physical_descriptors_used=len(np.unique(q[valid])),intervention_counts=np.bincount(q[valid]//6,minlength=4),lag_counts=np.bincount(q[valid]%6,minlength=6),distinct_observation_formulas_rounded_1e4=len(np.unique(np.round(d['code'][valid],4),axis=0)),contrast_support=Bstat(d['risk'],valid,False),average_signed_separation=Bstat(hs[...,0]-hs[...,1],valid),strict_rank_count=int(((diff!=0)&valid).sum()),positive_negative_rank=[int(((diff>0)&valid).sum()),int(((diff<0)&valid).sum())],stable_rank_count=int(agree.sum()),realized_hypothesis_logscore=Bstat(signed*np.sign(diff),valid&(diff!=0)),stable_hypothesis_logscore=Bstat(signed*np.sign(diff),agree),stable_logscore_by_winner=[Bstat(signed,agree&(diff>0)),Bstat(-signed,agree&(diff<0))],same_incoming_bill_and_reading_pairs=int((sm&both).sum()),different_questions_on_identical_history=int((~eq&sm&both).sum()),different_coarse_experiment_on_twin=int(((q[:,0]!=q[:,1])&both).sum()),different_full_question_on_twin=int((~eq&both).sum()),same_initial_information_then_new_opposite_bit=int(opposite.sum()),opposite_bit_changed_next_nominee=int((opposite&actsame).sum()),purchase_diff_across_twins=int((bmask['learned'][:,0]!=bmask['learned'][:,1]).sum()),mean_pair_price=Bstat(d['extra'],valid),gamma_metrics=perf)
 # Where did an available improvement drop out? Two held halves must each strictly beat what ordinary actually kept.
 # Descriptive funnel on the four executable programs, not a criterion for enrolling cases.
 target=data['ordinary'][...,0];better=np.ones((*space,4),bool)
 for h in halves:better &= h[:,:,None,:]>h[ar,br,target][...,None]
 def good(ids):return np.take_along_axis(better,np.broadcast_to(np.asarray(ids),space)[...,None],axis=-1)[...,0]
 anybetter=better.any(-1);pairhit=valid&(good(plus)|good(minus));maybe=valid&(good(nv[...,0])|good(nv[...,1]));actual=valid&good(data['forced'][...,2]);hold=valid&good(data['forced'][...,0]);took=bmask['learned']
 funnel=dict(halves=[24,24],visits=int(valid.size),any_alternative=int(anybetter.sum()),distinct_roots_with_alternative=len(np.unique(d['rt'][anybetter.any((1,2))])),any_on_valid=int((anybetter&valid).sum()),hypothesis_pair_includes_one=int(pairhit.sum()),signed_can_nominate_one=int(maybe.sum()),actual_read_nominates_one=int(actual.sum()),nominated_then_kept=int((actual&hold).sum()),final_better_including_veto_to_carry=int(hold.sum()),learned_bought_and_kept_better=int((took&hold).sum()),worse_other_half_not_counted=True)
 tests['opportunity_vs_ordinary']=funnel
 tests['opposite_most_likely_readings']=int((valid&((hs[...,0]-.5)*(hs[...,1]-.5)<0)).sum())
 # Same quantity of own questions, without choosing the cases using local feedback. Only compare observed, paid routes.
 sel=bmask['learned'];mass=lambda x:np.bincount(iv,weights=np.broadcast_to(x,space).mean((1,2))*w)
 vroot=mass(valid);proot=mass(sel);frac=proot.sum()/max(vroot.sum(),1.e-30);pboot=proot[rng].sum(1)/np.maximum(vroot[rng].sum(1),1.e-30)
 def matching(dv):
  aa=mass(dv*sel);bb=mass(dv*valid);mu=np.mean(aa-frac*bb);sim=aa[rng].mean(1)-pboot*bb[rng].mean(1);return [float(mu),*np.quantile(sim,[.025,.975]).tolist()]
 tests['same_purchase_fraction_shadow']=dict(p_given_eligible=frac,area=matching(As['forced']-As['ordinary']),future=matching(Gs['forced']-Gs['ordinary']),steps=matching(data['forced'][...,1]-data['ordinary'][...,1]),definition='learned minus mixture of physically executed own question and ordinary, same root-weighted fraction on eligible visits; not a new online arm')
 # First trace selected by mechanism not performance.
 evt=np.argwhere(valid&sw0);rule='first valid question whose two answers nominate different complete programs';gx=gi
 if not len(evt):evt=np.argwhere(valid&(d['table_v'][...,3,0]!=d['table_v'][...,3,1]));rule='first such when using uncalibrated evidence';gx=3
 ex=None
 if len(evt):
  i,b,t=map(int,evt[0]);qi=int(q[i,b,t]);aa,bb,tm,until=descriptor(qi,d['rules'][i]);nom=d['table_v'][i,b,t,gx];part=d['variants'][i,b,t,gx];old=d['O'][i,b,t]
  ex=dict(criterion=rule,root=int(d['rt'][i]),branch=b,rep=t,carried=int(d['inc'][i]),edit_rules=d['rules'][i],hypotheses=[int(plus[i,b,t]),int(minus[i,b,t])],prob_read_one=hs[i,b,t],intervene=[aa,bb,tm,until],coefficients=d['code'][i,b,t,1:-1],threshold=d['code'][i,b,t,-1],calibrated_gamma=float(GAM[gx]),nom_by_reading=nom,actual_reading=int(z[i,b,t]),paid_pair=int(d['extra'][i,b,t]),bought_by_main=bool(bmask['learned'][i,b,t]),forced_result=part,ordinary_result=old,held_mean_all_programs=Y[i,b],independent_effect_forced_minus_ordinary=float(Y[i,b,part[0]]-Y[i,b,old[0]]))
 practice=rd(H/'practice'/'done.json');st=rd(H/'practice'/'start.json');field=rd(H/'blind'/'done.json');fb=rd(H/'blind'/'start.json');bank=rd(H/'bank'/'done.json')
 fpath=H/'budget.csv'
 with fpath.open('x',encoding='utf8',newline='') as f0:
  vv=csv.writer(f0);vv.writerow(['policy','law','available_return_steps','fraction_confirmed','net_vs_carry_available']);vv.writerows(lines)
 o=dict(N=N,roots=M,visits=N*4,practice_cases=practice['cases'],duration=dict(archive=bank['utc']-rd(H/'bank'/'start.json')['utc'],fresh_practice=practice['utc']-st['utc'],fit=lk['seconds'],blind=field['utc']-fb['utc']),counts={k:sum((Counter(j['ct']) for j in r['shards']),Counter()) for k,r in [('practice',practice),('blind',field)]},source_steps=stat(d['ch'][:,None,None]),fit={a:lk[a] for a in ('full','quarter')},methods=out,contrasts=comps,on_selected_paid_cases=comp_buy,mechanism=tests,first_example=ex,audit=audit,curve=dig(fpath),code=dig(Path(__file__)));wr(H/'result.json',o);print(enc(dict(roots=M,N=N,valid=valids,paid=out['learned']['ninvest'],main=comps['learned__ordinary']['area']['balanced'],forced=comps['forced__mask']['future']['balanced'])),flush=True)
if __name__=='__main__':main()

