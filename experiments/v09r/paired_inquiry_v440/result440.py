from field440 import *
from data439 import D
import csv
def main():
 o=W/'field';audit=rd(o/'read.json');rows=[]
 for a in audit['shards']:
  f=o/f"read_{a['i']}.json.gz";assert dig(f)==a['sha']
  with gzip.open(f,'rb') as ff:rows+=json.load(ff)
 N=len(rows);id,iv,counts=np.unique([r['root'] for r in rows],return_inverse=True,return_counts=True);M=len(id);w=1/counts[iv];DRAWS=np.random.default_rng(44027690).integers(0,M,(2600,M));ii=np.arange(N)[:,None]
 def panel_shape(a):
  a=np.asarray(a,float);return np.broadcast_to(a[:,None] if a.ndim==1 else a,(N,2))
 def stat(a,m=1,interval=False):
  a=panel_shape(a);m=panel_shape(m);num=w*(a*m).mean(1);den=w*m.mean(1)
  if den.sum()==0:return None
  avg=float(num.sum()/den.sum())
  if not interval:return avg
  nr=np.bincount(iv,weights=num)[DRAWS].sum(1);dr=np.bincount(iv,weights=den)[DRAWS].sum(1);ok=dr>0
  return [avg,*map(float,np.quantile(nr[ok]/dr[ok],[.025,.975]))]
 def ci(a,m=1):return stat(a,m,True)
 def rr(k):return np.asarray([[z[k] for z in r['reps']] for r in rows])
 y=np.array([r['held'] for r in rows]);eff=np.zeros((N,4,2));eff[:,1:]=D[y].mean(1);pol={};measure={};direct=None
 def counts3(d,mask):
  d=panel_shape(d);m=panel_shape(mask)>0;return [int((m&(d>1e-12)).sum()),int((m&(abs(d)<=1e-12)).sum()),int((m&(d< -1e-12)).sum())]
 for name in ARMS:
  def arm(k):return np.asarray([[rep['arms'][name][k] for rep in r['reps']] for r in rows])
  q=arm('q');a=arm('a');no=arm('noread');C=arm('C');h=eff[ii,a];g=h[:,:,0]-h[:,:,1];hg=eff[ii,no];base=hg[:,:,0]-hg[:,:,1];delta=g-base;sw=a!=no;A=(1-C/B)*g
  measure[name]=dict(q=q,a=a,v=arm('v'),c0=arm('c0'),cq=arm('cq'),cf=arm('cf'),C=C,G=g,A=A)
  pol[name]=dict(query_counts=dict(Counter(describe(int(j)) for j in q.flat)),direct_local_whole=[int((q==0).sum()),int(((q>0)&(q<WHOLE)).sum()),int((q>=WHOLE).sum())],mean_steps=stat(C),goal=stat(h[:,:,0]),collateral=stat(h[:,:,1]),net=stat(g),area=stat(A),kept=stat(a!=0),max_cost=int(C.max()),confirmation_content=dict(changed=int(sw.sum()),lowered=int(((a==0)&sw).sum()),enabled=int(((a!=0)&sw).sum()),help_tie_hurt=counts3(delta,sw),net=ci(delta)),two_runs_different_questions=int((q[:,0]!=q[:,1]).sum()))
 Z=measure['direct'];cf=rr('counterfactual_panel');R_P=rr('pred');R_S=rr('st');CV=rr('cv');V0=rr('old');fixed=rd(W/'fit'/'calibration.json');mu=np.broadcast_to(np.array(fixed['mu']),CV.shape);jj=np.arange(2)[None,:]
 def comp(a,b,m=1):
  X=measure[a];Y=measure[b];g=X['G']-Y['G'];ch=(X['a']!=Y['a'])&(panel_shape(m)>0)
  return dict(steps=ci(X['C']-Y['C'],m),net=ci(g,m),area=ci(X['A']-Y['A'],m),new_question=int(((X['q']!=Y['q'])&(panel_shape(m)>0)).sum()),different_nominee=int(((X['v']!=Y['v'])&(panel_shape(m)>0)).sum()),changed_final=int(ch.sum()),help_tie_hurt=counts3(g,ch))
 pairs=[('paired','direct'),('paired','v439'),('paired','whole_again'),('paired','exchanged'),('paired','hidden'),('trained','direct'),('trained','v439'),('calibrated','direct'),('calibrated','trained'),('calibrated','cal_exchanged'),('calibrated','v439'),('calibrated','whole_again'),('v439','direct'),('whole_again','direct'),('fixed','direct')]
 co={a+'__'+b:comp(a,b) for a,b in pairs}
 for a,b in [('paired','exchanged'),('calibrated','cal_exchanged')]:assert np.array_equal(np.sort(measure[a]['q'].ravel()),np.sort(measure[b]['q'].ravel()))
 null=np.zeros((N,2,1));target=cf[:,:,:,6];cf0=np.concatenate([np.zeros((N,2,1,7)),cf],axis=2);Cset={}
 id0=[];ys=[]
 for s in rd(W/'pairs'/'done.json')['workers']:
  with np.load(W/'pairs'/f"block_{s['i']}.npz") as f0:id0.extend(f0['id'].tolist());ys.append(f0['y'])
 used=np.array([not dev(j) for j in id0]);_,si,sc=np.unique(np.asarray(id0)[used],return_inverse=True,return_counts=True);baseline=np.average(np.concatenate(ys)[used],axis=0,weights=1/sc[si]);assert np.max(np.abs(baseline[:,6]-np.asarray(fixed['mu'])))<1e-8
 stage_errors={}
 for name,en in [('paired',R_P),('trained',R_S)]:
  checks={}
  for label,pp,tt,ref in [('switch',en[:,:,:,0],cf[:,:,:,0],baseline[:,0]),('weighted_action_gain',en[:,:,:,1]-en[:,:,:,2],cf[:,:,:,1]-cf[:,:,:,2],baseline[:,1]-baseline[:,2]),('signed_delay',en[:,:,:,3],cf[:,:,:,3],baseline[:,3]),('extra_steps_normalized',en[:,:,:,4],cf[:,:,:,4],baseline[:,4])]:
   e1=((pp-tt)**2).mean(2);e0=((ref-tt)**2).mean(2);checks[label]=dict(model=stat(e1),training_average=stat(e0),improvement=ci(e0-e1))
  stage_errors[name]=checks
 # Multitask main and secondary forecasts. The alternate all-question diagnostics below use only post-lock observed full trajectories.
 for name,F in [('paired',R_P[:,:,:,5]),('trained',R_S[:,:,:,5]),('calibrated',CV),('v439',V0),('global',mu)]:
  sq=(F-target)**2;global_sq=(mu-target)**2;ord_err=((np.concatenate((null,F-target),2)-np.concatenate((null,F-target),2).mean(2,keepdims=True))**2).mean(2)
  qs=measure[name if name!='global' else 'fixed']['q'];Ghat=np.concatenate([null,F],2)[ii,jj,qs];tgt=cf0[ii,jj,qs];buy=qs>0;ref=measure[name if name!='global' else 'fixed'];g=ref['G']-Z['G'];al=ref['A']-Z['A'];switch=ref['a']!=Z['a']
  def sub(m):
   return dict(n=int(panel_shape(m).sum()),forecast_area=stat(Ghat,m),observed_two_run_area=ci(al,m),all_held_tapes_area=ci(tgt[:,:,6],m),all_held_tapes_net=ci(tgt[:,:,5],m),actual_net=ci(g,m),actual_step_delta=ci(ref['C']-Z['C'],m),observed_switch=stat(switch,m),paired_tape_switch=stat(tgt[:,:,0],m))
  Cset[name]=dict(paired_area_mse=stat(sq.mean(2)),mse_vs_training_global=ci((sq-global_sq).mean(2)),choice_centered_error=stat(ord_err),all=sub(1),purchased=sub(buy),local=sub((qs>0)&(qs<WHOLE)),whole=sub(qs>=WHOLE),alloption_switch_mse=None if name not in ('paired','trained') else stat((( (R_P if name=='paired' else R_S)[:,:,:,0]-cf[:,:,:,0])**2).mean(2)))
  if name in ('trained','paired'):
   s0=R_S if name=='trained' else R_P;pr=np.concatenate((null,s0[:,:,:,0]),axis=2)[ii,jj,qs];Cset[name]['p_switch_predicted_on_purchased']=stat(pr,buy)
 # Independent inventory sampled *after* the street decisions: not an implementable oracle.
 raw=U[y];opp=dict(all_amendments_same_observed_goal_collateral=int((D[y]==0).all((1,2,3)).sum()),some_amendment_positive_mean=int((raw.mean(1).max(1)>0).sum()));ex={}
 for name in ('paired','trained','calibrated'):
  s=measure[name];q=s['q'];dd=s['G']-Z['G']
  for label,m in [('help',dd>1e-12),('hurt',dd< -1e-12)]:
   idx=np.argwhere(m&(q>0))
   if len(idx):
    i,r=map(int,idx[0]);re=rows[i]['reps'][r];ex[name+'_'+label]=dict(root=rows[i]['root'],source=rows[i]['src'],rep=r,choice=describe(int(q[i,r])),purchased=re['arms'][name],ordinary=re['arms']['direct'],independent_net_delta=float(dd[i,r]))
 # Paired goal/collateral and signed availability vs action decomposition; report both, not a single final score.
 diag={}
 for a,b in [('paired','direct'),('trained','direct'),('calibrated','direct'),('calibrated','cal_exchanged')]:
  v,k=measure[a],measure[b];act=(1-v['C']/B)*(v['G']-k['G']);tm=(k['C']-v['C'])/B*k['G'];assert np.max(abs(act+tm-(v['A']-k['A'])))<1e-10
  diag[a+'__'+b]=dict(retained_action=ci(act),availability=ci(tm))
 with (W/'budget.csv').open('x',encoding='utf-8',newline='') as ff:
  writer=csv.writer(ff);writer.writerow(['policy','environment_steps','complete_fraction','available_net_gain'])
  for nm,v in measure.items():
   vals=[]
   for t in range(129):
    ready=v['C']<=t;u=stat(ready*v['G']);writer.writerow([nm,t,stat(ready),u]);vals.append(u)
   assert abs(np.mean(vals[:-1])-pol[nm]['area'])<1e-12
 a=rd(o/'done.json');hist=rd(W/'pairs'/'done.json');fit=rd(W/'fit'/'lock.json');tied=rr('rhash');samebill=rr('steps')[:,0]==rr('steps')[:,1];diff_head={}
 for name in ('paired','v439','trained','calibrated'):
  q=measure[name]['q'];m=samebill&(tied[:,0]!=tied[:,1]);diff_head[name]=dict(same_cost_different_first_content=int(m.sum()),changed_option=int((m&(q[:,0]!=q[:,1])).sum()))
 ans=dict(cases=N,roots=M,sequences=2*N,per_case_future=48,history={k:hist[k] for k in ('roots','train_roots','dev_roots','cases','samples')},checkpoints=[dict(steps=v['steps'],seconds=v['mark'],mse=v['mse']) for v in fit['selected']],secondary={k:fixed[k] for k in ('sources','calibration_roots','subselection_roots','beta','rank')},audit={k:audit[k] for k in ('roots','overlap','actual_final_decisions_checked','previous_root_union')},exchange=sum((Counter(v['exchange']) for v in audit['shards']),Counter()),arrivals=sum((Counter(v['counts']) for v in a['sources']),Counter()),field_wall_seconds=a['utc']-rd(o/'start.json')['utc'],metrics=pol,comparisons=co,calibration=Cset,paired_components=diag,opportunities=opp,first_feedback=diff_head,examples=ex,curve_sha=dig(W/'budget.csv'),analysis=dig(Path(__file__)))
 ans['forecast_parts_external']=stage_errors;wr(W/'result.json',ans);print(enc(dict(cases=N,roots=M,methods={k:[a['direct_local_whole'],a['net'],a['area']] for k,a in pol.items()})),flush=True)
if __name__=='__main__':main()

