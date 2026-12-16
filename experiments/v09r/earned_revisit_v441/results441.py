from field441 import *
import csv
def main():
 o=W/'field';audit=rd(o/'read.json');rs=[]
 for s in audit['shards']:
  f=o/f"read_{s['i']}.json.gz";assert dig(f)==s['sha']
  with gzip.open(f,'rb') as fp:rs+=json.load(fp)
 N=len(rs);root=np.array([r['root'] for r in rs]);uid,iv,ct=np.unique(root,return_inverse=True,return_counts=True);M=len(uid);w=1/ct[iv];rng=np.random.default_rng(44178081);bs=rng.integers(M,size=(2600,M));ix=np.arange(N)[:,None];lock=rd(W/'fit'/'lock.json')
 def broad(a):
  a=np.asarray(a,float);return np.broadcast_to(a[:,None] if a.ndim==1 else a,(N,2))
 def stat(a,m=1,ci=False):
  a=broad(a);m=broad(m);num=(a*m).mean(1)*w;den=m.mean(1)*w
  if den.sum()==0:return None
  mu=float(num.sum()/den.sum())
  if not ci:return mu
  nf=np.bincount(iv,weights=num)[bs].sum(1);df=np.bincount(iv,weights=den)[bs].sum(1);ok=df>0;return [mu,*map(float,np.quantile(nf[ok]/df[ok],[.025,.975]))]
 def ci(a,m=1):return stat(a,m,True)
 def sig3(x,m=1):
  x=broad(x);m=broad(m)>0;return [int((m&(x>1e-12)).sum()),int((m&(abs(x)<=1e-12)).sum()),int((m&(x< -1e-12)).sum())]
 def reps(b,k):return np.asarray([[z[k] for z in r['streams'][b]] for r in rs])
 def aa(b,n,k):return np.asarray([[z['arms'][n][k] for z in r['streams'][b]] for r in rs])
 Y=np.asarray([r['future'] for r in rs]);V=Y.mean(2);inc=np.asarray([r['inc'] for r in rs]);ch=np.asarray([r['cH'] for r in rs]);own=np.array([r['own_fore'] for r in rs]);fresh=np.array([r['new_fore'] for r in rs]);hist=lock['rho'];banks={};measures={};comps={};transfer={};fx={};curves=[];bills={}
 for b,n in enumerate(('same','changed')):
  vals=V[:,b,:];ref=vals[np.arange(N),inc];g0=ref-vals[:,0];aold=own;anew=fresh;truth=np.stack([vals[:,v]-vals[:,u] for u,v in PAIRS],axis=1)
  se0=((fresh-truth)**2).mean(1);se1=((own-truth)**2).mean(1);ll=np.log(reps(b,'old_p')/reps(b,'fresh_p'));llterm=np.log(reps(b,'old_terminal')/reps(b,'fresh_terminal'));rhos=reps(b,'rs');rterm=reps(b,'rt')
  fx[b]=dict(ll=ll,llterm=llterm,rho=rhos,rt=rterm,prior_error_gain=se0-se1,inc=g0);transfer[n]=dict(own_vs_no_history_common_log_score=ci(ll),terminal_only_log_score=ci(llterm),process_conditional_log_score=ci(ll-llterm),rho_after_identical_first_test=ci(rhos),rho_terminal_only=ci(rterm),loss_of_trust_count=int((rhos<hist-1e-12).sum()),gain_of_trust_count=int((rhos>hist+1e-12).sum()),unchanged_trust=int(np.isclose(rhos,hist,rtol=0,atol=1e-12).sum()),before_any_return_own_effect_mse=stat(se1),before_any_return_no_history_mse=stat(se0),own_mse_improvement=ci(se0-se1),legacy_gain_vs_original=ci(g0),legacy_help_tie_hurt=[int((g0>0).sum()),int((g0==0).sum()),int((g0<0).sum())])
  banks[n]={};measures[n]={};comps[n]={}
  for m in METHODS:
   q=aa(b,m,'q');act=aa(b,m,'a');pr=aa(b,m,'v');C=aa(b,m,'total');pre=aa(b,m,'if_hide_final');g=vals[ix,act]-ref[:,None];net0=vals[ix,act]-vals[ix,0];last=vals[ix,act]-vals[ix,pre];A=(1-C/B)*g;cc=(act!=pre);opt=aa(b,m,'before_final');post=aa(b,m,'after_final')
   measures[n][m]=dict(q=q,act=act,pr=pr,G=g,A=A,C=C,last=last,allgain=net0,rec=post);pol=dict(direct_prefix_whole=[int((q<0).sum()),int(((q>=0)&(q<4)).sum()),int((q>=4).sum())],tickets=dict(Counter(queryname(int(j)) for j in q.flat)),return_steps=stat(C),total_including_source=stat(C+ch[:,None]),gain_vs_incumbent=stat(g),gain_vs_original=stat(net0),area128=stat(A),mean_trust_after_optional=stat(opt),mean_trust_after_final=stat(post),retained_different_action=int((act!=inc[:,None]).sum()),sum_help_tie_hurt=sig3(g),independent_confirmation=dict(decisions_changed=int(cc.sum()),newly_approved=int((cc&(act!=inc[:,None])).sum()),veto=int((cc&(act==inc[:,None])).sum()),net_vs_masked_final=ci(last),help_tie_hurt_on_changed=sig3(last,cc)))
   points=[]
   for cap in range(129):
    av=C<=cap;u=stat(av*g);points.append(u);curves.append([n,m,cap,stat(av),u,stat(av&(g>0)),stat(av&(g<0))])
   assert abs(np.mean(points[:128])-pol['area128'])<1e-12
   banks[n][m]=pol
  def cmp(m,k,mask=1):
   a=measures[n][m];c=measures[n][k];dy=a['G']-c['G'];sw=(a['act']!=c['act'])&(broad(mask)>0)
   return dict(future=ci(dy,mask),area=ci(a['A']-c['A'],mask),steps=ci(a['C']-c['C'],mask),different_q=int(((a['q']!=c['q'])&(broad(mask)>0)).sum()),different_final=int(sw.sum()),help_tie_hurt_on_changed=sig3(dy,sw))
  for m,k in [('active','ordinary'),('active','whole_again'),('active','pool'),('active','fresh'),('active','fixed'),('active','fixed_same'),('pool','fresh'),('ordinary','fresh'),('ordinary','whole_again')]:comps[n][m+'__'+k]=cmp(m,k)
  bills[n]=dict(first=ci(reps(b,'cp')),all_with_same_origin=True)
 both={}
 for m,k in [('active','ordinary'),('active','pool'),('active','fresh'),('active','fixed_same'),('pool','fresh')]:
  c=[]
  for n in ('same','changed'):
   a=measures[n][m];z=measures[n][k];c.append([a['A']-z['A'],a['G']-z['G'],a['C']-z['C']])
  both[m+'__'+k]=dict(same_minus_changed_area=ci(c[0][0]-c[1][0]),same_minus_changed_gain=ci(c[0][1]-c[1][1]),balanced_area=ci((c[0][0]+c[1][0])/2),balanced_gain=ci((c[0][1]+c[1][1])/2))
 qsame=reps(0,'q');qnew=reps(1,'q');z0=reps(0,'cz');z1=reps(1,'cz');sameall=(reps(0,'sig')==reps(1,'sig')).all(-1);sameprice=reps(0,'cp')==reps(1,'cp');samefull=(z0==z1)&sameprice;assert not ((qsame!=qnew)&samefull).any();cmpa=measures['same']['active']['act']!=measures['changed']['active']['act']
 rdiff=fx[0]['rho']-fx[1]['rho'];mt=sameall&(z0!=z1)
 mech=dict(mean_old_trust_same_minus_changed=ci(rdiff),terminal_only_same_minus_changed=ci(fx[0]['rt']-fx[1]['rt']),process_contribution_to_trust_gap=ci(rdiff-(fx[0]['rt']-fx[1]['rt'])),own_log_score_same_minus_changed=ci(fx[0]['ll']-fx[1]['ll']),first_task_all_terminal_bits_and_lengths_match=int(sameall.sum()),in_that_process_codes_different=int(mt.sum()),in_that_question_changed=int((mt&(qsame!=qnew)).sum()),identical_token_and_bill=int(samefull.sum()),questions_changed_when_identical=int((samefull&(qsame!=qnew)).sum()),different_test_across_twin_branches=int((qsame!=qnew).sum()),different_final_across_twin_branches=int(cmpa.sum()))
 src=fx[0]['inc'];sw=fx[1]['inc'];rank=lambda vv:np.stack([vv[:,b]-vv[:,a] for a,b in PAIRS],1);ra=rank(V[:,0]);rb=rank(V[:,1]);strict=np.any(ra*rb<0,axis=1);after=inc!=0
 room=dict(same_case_strict_empirical_pair_order_reversal=int(strict.sum()),at_least_one_whole_candidate_effect_changed=int((abs(ra-rb)>1e-12).any(1).sum()),historical_incumbent_nonoriginal=int(after.sum()),same_help_to_changed_harm=int(((src>0)&(sw<0)).sum()),any_observed_better_than_incumbent=[int((V[:,b].max(1)-V[:,b][np.arange(N),inc]>1e-12).sum()) for b in (0,1)],old_incumbent_same_minus_changed=ci(src-sw))
 ex={}
 for n in ('same','changed'):
  a=measures[n]['active'];p=measures[n]['pool'];dy=a['G']-p['G']
  for key,m in [('adaptive_better_than_pool',dy>1e-12),('adaptive_worse_than_pool',dy< -1e-12)]:
   pos=np.argwhere(m)
   if len(pos):
    i,j=map(int,pos[0]);r=rs[i];b=int(n=='changed');rec=r['streams'][b][j];ex[n+'_'+key]=dict(root=r['root'],source=r['src'],inc=r['inc'],source_cost=r['cH'],source_receipts=r['source'],first_observed=rec['cz'],rho_after_first=rec['rs'],prior_rho=hist,delta_vs_pool=float(dy[i,j]),active=rec['arms']['active'],pool=rec['arms']['pool'])
 cp=W/'budget.csv'
 with cp.open('x',encoding='utf8',newline='') as ff:
  writer=csv.writer(ff);writer.writerow(['return_law','policy','return_steps_available','completed','available_net_vs_carried_action','using_better_than_carried','using_worse_than_carried']);writer.writerows(curves)
 pd=rd(W/'practice'/'done.json');fd=rd(o/'done.json');F=rd(W/'fit'/'lock.json');out=dict(cases=N,roots=M,source_visits=N,returns_per_condition=N*2,total_return_decisions=N*4,held_tapes_per_return_law=48,shared_history_steps=ci(ch),source_to_return=bills,trust_prior=hist,concentration=F['k'],fit=F['bank'],practice_counts=sum((Counter(s['counts']) for s in pd['shards']),Counter()),field_counts=sum((Counter(s['ct']) for s in fd['shards']),Counter()),runtime=dict(practice_seconds=pd['utc']-rd(W/'practice'/'start.json')['utc'],field_seconds=fd['utc']-rd(o/'start.json')['utc'],parameter_fit_seconds=F['fit_seconds']),methods=banks,comparisons=comps,interactions=both,previous_evidence=transfer,twins=mech,opportunities=room,examples=ex,verified={k:audit[k] for k in ('overlap','practice_roots','equal_first_five_frames','different_whole_paths','at_least_one_physical_difference','real_final_decisions')},budget=dig(cp),code=dig(Path(__file__)))
 # Independent disjoint-tape check of whether a physical regime shift actually reverses a legal whole-action comparison.
 hv=[Y[:,:,h::2].mean(2) for h in (0,1)];rel=[np.stack([z[:,:,b]-z[:,:,a] for a,b in PAIRS],-1) for z in hv];rev=[z[:,0]*z[:,1]<0 for z in rel];pooled_both=rev[0]&rev[1]&(rel[0][:,0]*rel[1][:,0]>0);mhs=[z.any(1) for z in rev];cold={}
 for b,mode in enumerate(('same','changed')):
  for mn in ('ordinary','pool','fresh'):
   aa0=measures[mode]['active'];bb0=measures[mode][mn];dx=[];dd=[]
   for k0 in (0,1):
    tar=hv[1-k0][:,b];a1=tar[ix,aa0['act']]-tar[ix,inc[:,None]];b1=tar[ix,bb0['act']]-tar[ix,inc[:,None]];dx.append(a1-b1);dd.append((1-aa0['C']/B)*a1-(1-bb0['C']/B)*b1)
   ms=[broad(v) for v in mhs];den=(ms[0]+ms[1])/2;d1=np.divide((ms[0]*dx[0]+ms[1]*dx[1])/2,den,out=np.zeros_like(den),where=den>0);d2=np.divide((ms[0]*dd[0]+ms[1]*dd[1])/2,den,out=np.zeros_like(den),where=den>0);cold[mode+'_active_minus_'+mn]=dict(net=ci(d1,den),area=ci(d2,den))
 out['split_sensitivity']=dict(tapes_per_half=24,root_case_selections=[int(v.sum()) for v in mhs],same_pair_order_flip_same_direction_on_both_halves=int(pooled_both.any(1).sum()),held_other_half=cold,protocol=dig(W/'SENSITIVITY.md'));out['twins']['same_weight_higher_equal_lower']=sig3(rdiff);wr(W/'result.json',out);print(enc(dict(cases=N,roots=M,rho=hist,gap=mech['mean_old_trust_same_minus_changed'],primary={n:comps[n]['active__ordinary'] for n in comps})),flush=True)
if __name__=='__main__':main()

