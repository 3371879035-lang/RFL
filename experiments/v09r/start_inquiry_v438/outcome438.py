from data438 import *
from collections import defaultdict
def main():
 o=H/'field';audit=rd(o/'read.json');rows=[]
 for v in audit['shards']:
  f=o/f"rows_{v['i']}.json.gz";assert dig(f)==v['sha']
  with gzip.open(f,'rb') as h:rows+=json.load(h)
 R=len(rows);rid,inv,nr=np.unique([r['root'] for r in rows],return_inverse=True,return_counts=True);M=len(rid);wt=1/nr[inv];rng=np.random.default_rng(43810447);draw=rng.integers(0,M,(2600,M))
 def ci(x,flag=None):
  x=np.asarray(x,dtype=float)
  if x.ndim==2:x=x.mean(1)
  mask=np.ones(R) if flag is None else np.asarray(flag,float)
  if mask.sum()==0:return None
  a=np.bincount(inv,weights=x*wt*mask);b=np.bincount(inv,weights=wt*mask);num=a[draw].sum(1);den=b[draw].sum(1);return [float(a.sum()/b.sum()),*map(float,np.quantile(num[den>0]/den[den>0],[.025,.975]))]
 def avg(x,flag=None):
  v=ci0(x,flag);return None if v is None else float(v)
 def ci0(x,flag):
  z=np.asarray(x,dtype=float);z=z.mean(1) if z.ndim==2 else z;ww=wt if flag is None else wt*flag
  return None if not ww.sum() else np.average(z,weights=ww)
 def mat(k):return np.array([[[v[a][k] for a in ('D','P')] for v in r['locks']] for r in rows])
 act=mat('act');cost=mat('steps');E=np.asarray([r['held'] for r in rows]);obs=np.zeros((R,48,4,2),int);obs[:,:,1:,:]=D[E];pred=np.array([r['p']['adv'] for r in rows]);choose=np.array([r['start']=='D' for r in rows],bool);pre=np.array([r['p']['hyp'] for r in rows]);elig=1*np.ones(R)
 cl=defaultdict(list)
 for i,r in enumerate(rows):cl[tuple(r['source'][:3])].append(i)
 ran=choose.copy();ps=np.zeros(R)
 for (src,k,win),idx in cl.items():
  ix=np.array(sorted(idx,key=lambda i:rows[i]['source'][3]));rg=np.random.default_rng(43800701+src*491+win*29+(k=='T')*1877);ran[ix]=choose[ix][rg.permutation(len(ix))];ps[ix]=choose[ix].mean();assert ran[ix].sum()==choose[ix].sum()
 wfun=lambda c:np.maximum(0,1-c/128);b=wfun(cost);ix=np.arange(R)[:,None,None];route=lambda a,pr:a[:,:,1]+(a[:,:,0]-a[:,:,1])*np.asarray(pr).reshape(-1,1)
 go=obs.mean(1)[:,:,0][ix,act];ls=obs.mean(1)[:,:,1][ix,act];G=go-ls;aval=b*G
 policies={'model':choose,'always_D':elig,'ordinary_P':0*elig,'shuffled_fixed':ran,'shuffled_mean':ps}
 pol={}
 for nm,pr in policies.items():
  metrics={'A128':aval,'net':G,'goal':go,'collateral_change':ls,'steps':cost,'left_original':act!=0,'beneficial_kept':(act!=0)&(G>0),'worse_kept':(act!=0)&(G<0)}
  pol[nm]={k:avg(route(v.astype(float),pr)) for k,v in metrics.items()};pol[nm]['discretionary_D']=float(avg(pr));pol[nm]['available_net_at']={str(t):avg(route((cost<=t)*G,pr)) for t in (32,48,64,80,96,112,128)}
 def diff(a,p,q):return route(a,p)-route(a,q)
 contrasts={}
 for p,q in [('model','ordinary_P'),('model','shuffled_mean'),('model','shuffled_fixed'),('model','always_D'),('always_D','ordinary_P')]:
  contrasts[p+'__'+q]={lbl:ci(diff(a,policies[p],policies[q])) for lbl,a in [('A128',aval),('net',G),('steps',cost)]}
 dA=aval[:,:,0]-aval[:,:,1];dG=G[:,:,0]-G[:,:,1];dC=cost[:,:,0]-cost[:,:,1];change=act[:,:,0]!=act[:,:,1]
 def group(mask):
  return dict(cases=int(mask.sum()),avg_prediction=avg(pred,mask),actual_adv=ci(dA,mask),net_adv=ci(dG,mask),step_diff=ci(dC,mask),different_acts=avg(change,mask),route_better_tie_worse=[avg(dG>1e-12,mask),avg(abs(dG)<=1e-12,mask),avg(dG< -1e-12,mask)])
 groups={n:group(m) for n,m in [('bought_D',choose),('took_P',~choose),('all',np.ones(R,bool))]}
 groups['by_domain']={k:dict(chosen_D=avg(choose,np.array([r['source'][1]==k for r in rows])),targeting=ci(diff(aval,choose,ps),np.array([r['source'][1]==k for r in rows]))) for k in 'UT'}
 lo,hi=np.quantile(pred,[.2,.8]);rang=dict(min=float(pred.min()),max=float(pred.max()),p20=float(lo),p80=float(hi))
 if hi>lo:
  rang['lowest']=group(pred<=lo);rang['highest']=group(pred>=hi)
 def contrast_mask(v,lm,hm):
  v=np.asarray(v).mean(1);series=[]
  for flag in (lm,hm):
   a=np.bincount(inv,weights=wt*flag*v);b0=np.bincount(inv,weights=wt*flag);ns=b0[draw].sum(1);series.append((a[draw].sum(1),ns,a.sum()/b0.sum()))
  (u,n1,lval),(v2,n2,hval)=series;ok=(n1>0)&(n2>0);return [float(hval-lval),*map(float,np.quantile(v2[ok]/n2[ok]-u[ok]/n1[ok],[.025,.975]))]
 if hi>lo:rang['high_minus_low']=contrast_mask(dA,pred<=lo,pred>=hi)
 groups['preforecast_ranks']=rang
 # Correctly charge time even when both eventually leave the same change. Algebraic decomposition, not causal attribution to its internals.
 split=dict(policy_change=avg(choose[:,None]*b[:,:,0]*dG),earlier_availability=avg(choose[:,None]*(b[:,:,0]-b[:,:,1])*G[:,:,1]))
 assert abs(sum(split.values())-contrasts['model__ordinary_P']['A128'][0])<1e-12
 preact=obs[:,:,:,0]-obs[:,:,:,1];Yrep=[]
 for sl,rp in [(slice(None,24),0),(slice(24,None),1)]:
  g=preact[:,sl].mean(1)[np.arange(R)[:,None],act[:,rp,:]];Yrep.append(b[:,rp,:]*g)
 a1,a2=Yrep;pick=a1[:,0]>a1[:,1];a1d=a1[:,0]-a1[:,1];a2d=a2[:,0]-a2[:,1];mu1=avg(a1d);mu2=avg(a2d);den=np.sqrt(avg((a1d-mu1)**2)*avg((a2d-mu2)**2))
 stability=dict(first_positive=int(pick.sum()),first_negative=int((a1d<0).sum()),first_tie=int((a1d==0).sum()),repeat_effect_second_given_positive=ci(a2d,pick),repeat_effect_second_given_negative=ci(a2d,a1d<0),repeat_after_select_vs_P=ci(pick*a2d),weighted_correlation=float(avg((a1d-mu1)*(a2d-mu2))/den) if den else None,optimistic_looking_at_same_realization_gain_over_P=avg(np.maximum(dA,0)))
 stability['repeat_direction_counts']=[[int(((np.sign(a1d)==sg)&(np.sign(a2d)==tg)).sum()) for tg in (-1,0,1)] for sg in (-1,0,1)]
 examples={}
 for label,mask in [('skipped_but_D_better_both',(a1d>0)&(a2d>0)&(~choose)),('took_P_and_P_better_both',(a1d<0)&(a2d<0)&(~choose)),('took_D_and_D_better_both',(a1d>0)&(a2d>0)&choose),('took_D_but_P_better_both',(a1d<0)&(a2d<0)&choose)]:
  idx=np.flatnonzero(mask)
  if len(idx):
   j=int(idx[0]);ex=rows[j];examples[label]=dict(source=ex['source'],case_root=ex['root'],startup=ex['start'],expected_adv=float(pred[j]),two_realized_independent_adv=[float(a1d[j]),float(a2d[j])],first_signals=[{rt:l[rt]['first'] for rt in ['D','P']} for l in ex['locks']],final_actions=act[j].tolist(),nominated=[[l[rt]['nom'] for rt in ['D','P']] for l in ex['locks']],purchased_steps=cost[j].tolist(),matching_examples=int(len(idx)))
 # Honest forecast of which retained whole change does better on one fresh physical perturbation, H=[D worse,tie,D better].
 sigs=[];stable_brier={}
 for rep in (0,1):
  dd=act[:,rep,0];pp=act[:,rep,1];index=np.arange(R)[:,None];ts=np.arange(48)[None,:];h=np.eye(3)[1+np.sign(preact[index,ts,dd[:,None]]-preact[index,ts,pp[:,None]])].mean(1);sigs.append(h)
 for polname in ('chosen','D','P'):
  gains=[];unseen=0
  for rep in (0,1):
   post=[]
   for i,r in enumerate(rows):
    wh=r['start'] if polname=='chosen' else polname;t=r['locks'][rep][wh]['post']
    if t is None:unseen+=1;t=r['p']['hyp']
    post.append(t)
   po=np.asarray(post);hh=sigs[rep];gains.append(np.sum(pre*pre-2*pre*hh-po*po+2*po*hh,axis=1))
  stable_brier[polname]=dict(gain_over_pre=ci(np.stack(gains,1)),unseen_keep_prior=unseen)
 # How much room is there for any choice among these three legal interventions on these 48 tapes?
 # A null across every archived perturbation is not a proof that a candidate can never work.
 options=preact[:,:,1:];om=options.mean(1);none=~np.any(obs[:,:,1:,:]!=0,axis=(1,2,3));anyhelp=om.max(1)>0;mixed=np.any((options.min(1)<0)&(options.max(1)>0),axis=1)
 nom=mat('nom');kd=act[:,:,0]!=0;kp=act[:,:,1]!=0
 pipeline=dict(no_observed_change_for_any_of_three=int(none.sum()),any_positive_mean_candidate=int(anyhelp.sum()),same_candidate_has_both_signs=int(mixed.sum()),different_nomination_pairs=int((nom[:,:,0]!=nom[:,:,1]).sum()),different_retained_action_pairs=int(change.sum()),same_retained_action_pairs=int((~change).sum()),different_retained_and_different_future_net_pairs=int((change&(abs(dG)>1e-12)).sum()),D_kept_P_not=int((kd&~kp).sum()),P_kept_D_not=int((kp&~kd).sum()),changed_acts_on_available_positive=avg(change,anyhelp),per_group_actual_opportunity={a:avg(anyhelp,mask) for a,mask in [('choose_D',choose),('choose_P',~choose)]})
 sumh=np.array([avg(np.stack([a[:,j] for a in sigs],1)) for j in range(3)])
 quality=dict(first_observation_Brier=stable_brier,observed_future_H=sumh.tolist(),predicted_H=[avg(pre[:,j]) for j in range(3)],mse_realized_adv=avg((pred-dA.mean(1))**2))
 cnt=Counter()
 for r in rows:
  for l in r['locks']:
   for route_ in ('P','D'):
    mm=l[route_];cnt[f'{route_}_'+mode(mm['q'])]+=1
  cnt['actual_initiated_D_cases']+=r['start']=='D'
 res=dict(cases=R,distinct_roots=M,acquisition_pairs=2*R,validation_tapes_per_case=48,cases_choose_D=int(choose.sum()),cases_choose_P=int((~choose).sum()),unweighted=cnt,policies=pol,comparisons=contrasts,groups=groups,model_minus_P_decomposition=split,stability=stability,forecasts=quality,audit=audit,fit_head={k:v for k,v in rd(H/'fit'/'lock.json').items() if k not in ('labels','grid')},native={p:{'secs':rd(H/p/'done.json')['utc']-rd(H/p/'start.json')['utc'],'total':dict(sum((Counter(w.get('counts',w.get('ct',{}))) for w in rd(H/p/'done.json')['workers']),Counter()))} for p in ('practice','field')},result_code=dig(Path(__file__)))
 res['pipeline']=pipeline;res['illustrations']=examples
 wr(H/'result.json',res);print(enc({k:res[k] for k in ('cases','distinct_roots','cases_choose_D','comparisons','groups','stability')}),flush=True)
if __name__=='__main__':main()

