"""Read captured post-decision real trials only. Zero on both arms is not causal equivalence."""
from pathlib import Path
from collections import Counter
import json, gzip, hashlib, csv
import numpy as np
P=Path(__file__).resolve().parent
ROUTES=['adaptive','info428','omit_target_value','raw_rehearsal','fixed_target','fixed_contrast','coin']
AR=ROUTES+['ordinary','own_mask','ordinary_own','confirm','before']
LABEL=dict(adaptive='新模型：比较两次实践机会',info428='V428：按预计信息选',omit_target_value='不计放弃目标机会',raw_rehearsal='未校准的历史推演',fixed_target='固定重试目标（同一读法）',fixed_contrast='固定试另一法（同一读法）',coin='公开随机（同一读法）',ordinary='普通补练（两次都练目标）',own_mask='新模型同轨迹，只读计分',ordinary_own='新模型同轨迹，普通累计',confirm='只在最后确认目标（少一次）',before='打平后直接决定（少两次）')
def read(p):return json.loads(p.read_bytes())
def save(p,v):
 with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,allow_nan=False,indent=2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arm(r,k):
 if k=='confirm':return -1,r['confirmation_only']['keep'],r['cost9']
 if k=='before':return -1,r['before']['old'],0
 d=r['route'][k] if k in ROUTES else 0 if k=='ordinary' else r['route']['adaptive'];f=r['fork'][str(d)];return d,f['ordinary' if k in ('ordinary','ordinary_own') else 'masked' if k=='own_mask' else 'full'],r['cost8'][d]+r['cost9']
def average(x):return float(np.mean(x)) if len(x) else None
def pack(rows):
 if not rows:return dict(n=0)
 n=len(rows);h=np.array([r['halves'] for r in rows])[:,:,0]/16.;y=h.mean(1);id0=np.array([r['root'] for r in rows]);_,j,cc=np.unique(id0,return_inverse=True,return_counts=True);src=np.array([r['i'] for r in rows]);win=np.array([r['w'] for r in rows]);rng=range(n);b=np.array([r['base8'] for r in rows]);route={};A={};cost={};tab={}
 for k in AR:
  v=np.array([arm(r,k) for r in rows]);route[k],A[k],cost[k]=v.T
 for k in AR:
  D=A['adaptive']-A[k];v=D*y;changed=(D!=0);sv=np.unique(src);ll=[average(v[src!=i]) for i in sv] if len(sv)>1 else []
  tab[k]=dict(contrast=(None if k in ('confirm','before') else int(route[k].sum())),keep=int(A[k].sum()),steps=int(cost[k].sum()),future_net=average(A[k]*y),two_eval_halves=(A[k][:,None]*h).mean(0).tolist(),delta_self=average(v),delta_root_equal=float(np.average(v,weights=1/cc[j])),route_different=(None if k in ('confirm','before') else int((route['adaptive']!=route[k]).sum())),decision_different=int(changed.sum()),better=int((v>0).sum()),worse=int((v<0).sum()),changed_tied=int((changed&(v==0)).sum()),difference_eval_halves=(D[:,None]*h).mean(0).tolist(),difference_window_halves=[average(v[mask]) for mask in (win<24,win>=24)],by_source={str(i):dict(n=int((src==i).sum()),delta=average(v[src==i])) for i in sv},leave_one_source_out=[min(ll),max(ll)] if ll else None)
 ds=np.column_stack([A['fixed_target']-A['confirm'],A['fixed_contrast']-A['confirm']]);real=ds*y[:,None];g=np.array([r['g_hat'] for r in rows]);raw=np.array([r['g_raw'] for r in rows]);op=np.array([r['opportunity']['raw'][r['base8']] for r in rows]);d=route['adaptive'];ridx=np.arange(n);which=np.array([0,1]);t8=np.array([r['observed8'] for r in rows],dtype=int)//16-2;selgain=real[ridx,d];pred=g[ridx,d];dist=real[:,1]-real[:,0];gap=g[:,1]-g[:,0];dups=(ds[:,1]!=ds[:,0]);learned=[]
 for k in (0,1):
  e=ds[:,k,None]*h;ke=ds[:,k];locked=op[:,k,:];realfields=np.column_stack((real[:,k],A['fixed_target' if k==0 else 'fixed_contrast'],ke>0,ke<0,np.maximum(real[:,k],0),np.maximum(-real[:,k],0),np.all(e>0,1),np.all(e<0,1),(ke!=0)&~np.all(e>0,1)&~np.all(e<0,1)))
  learned.append(dict(observed=realfields.mean(0).tolist(),preforecast_fields=locked.mean(0).tolist(),mean_raw=average(raw[:,k]),mean_corrected=average(g[:,k]),mean_observed=average(real[:,k]),mse_raw=average((raw[:,k]-real[:,k])**2),mse_corrected=average((g[:,k]-real[:,k])**2),mse_predict_zero=average(real[:,k]**2),changed=int((ke!=0).sum()),both_support=int(np.all(e>0,1).sum()),both_oppose=int(np.all(e<0,1).sum()),other_changed=int(((ke!=0)&~np.all(e>0,1)&~np.all(e<0,1)).sum())))
 def detail(m):
  return dict(n=int(m.sum()),estimated_T=average(g[m,0]),estimated_C=average(g[m,1]),realized_T=average(real[m,0]),realized_C=average(real[m,1]),actual_picked=average(selgain[m]),target_paid_nonzero=int(np.count_nonzero(t8[m,0])),alternative_paid_nonzero=int(np.count_nonzero(t8[m,1])),rank_right=int(((np.sign(gap)==np.sign(dist))&(dist!=0)&m).sum()),rank_wrong=int(((np.sign(gap)!=np.sign(dist))&(dist!=0)&m).sum()),rank_unresolved=int(((dist==0)&m).sum()))
 misses=[]
 for k in rng:
  if d[k]==1 and t8[k,0]!=0:
   rr=rows[k];misses.append(dict(i=rr['i'],w=rr['w'],track=rr['k'],u=rr['u'],root=rr['root'],net_t=int(t8[k,0]),net_c=int(t8[k,1]),net_confirm=int(rr['observed9']//16-2),G=g[k].tolist(),keepT=int(A['fixed_target'][k]),keepC=int(A['fixed_contrast'][k]),a0=int(A['confirm'][k]),held_halves=(h[k]*16).astype(int).tolist()))
 ch=A['adaptive']-A['confirm'];fact=np.array([r['fork'][str(d[i])]['strong'] is not None for i,r in enumerate(rows)]);no=(d==1)&(t8[:,0]!=0)
 sel=dict(heads=learned,old_vs_new_routes=tab['info428']['route_different'],choice_depends_on_base=sum(len(set(r['routes_by_base']))>1 for r in rows),fixed_branches_choose_different=int(dups.sum()),nonzero_between_branches=int((dist!=0).sum()),correct_when_consequential=int(((d==1)&(dist>0)|(d==0)&(dist<0)).sum()),wrong_when_consequential=int(((d==0)&(dist>0)|(d==1)&(dist<0)).sum()),unchanged_or_held_tied=int((dist==0).sum()),choice_groups={str(k):detail(d==k) for k in (0,1)},by_observed_base={str(k):dict(n=int((b==k).sum()),selected_alt=int(((b==k)&(d==1)).sum())) for k in range(4)},both_predictions_nonpositive=detail(np.max(g,axis=1)<=0),opportunity_omission_disagrees=detail(d!=route['omit_target_value']),expected_selected=average(pred),actual_selected=average(selgain),target_counterfactual_nonzero_when_alt=misses,misses_net_against_fixed=average((dist*no)),named_target_explanation=int(fact.sum()),upstream_process_status=dict(Counter(r['process_status'] for r in rows)),final_vs_confirmation_split={'upgrade':int((ch>0).sum()),'withdraw':int((ch<0).sum()),'unchanged':int((ch==0).sum())},after_target_seen_two_tie=tab['before']['decision_different'],CPU_excluded_from_practice_budget=True)
 return dict(n=n,distinct_roots=len(cc),sources=len(np.unique(src)),policies=tab,selection=sel)
def main():
 o=P/'blind1';a=read(o/'audit.json');v=read(o/'exit.json');fit=read(P/'fit'/'model.json');assert a['complete'] and a['native']==sha(o/'exit.json') and a['code']==sha(P/'audit429.py')
 allrows=[]
 for i in range(8):
  f=o/f'verified_{i}.json.gz';assert sha(f)==a['workers'][i]['sha']
  with gzip.open(f,'rt',encoding='utf8') as q:allrows+=json.load(q)
 main=[r for r in allrows if r['stratum']==1 and r['tie']];side=[r for r in allrows if r['stratum']==2 and r['tie']];other=[r for r in allrows if r['stratum']==1 and not r['tie']];x=pack(main);s=pack(side);assert len(main)+len(other)==a['counts']['primary']
 ys=[np.mean([v[0] for v in r['halves']])/16 for r in other];non=[y*(r['before']['old']-r['before']['ordinary']) for y,r in zip(ys,other)]
 out=dict(complete=True,task='new blind windows, no updating after start',primary=x,secondary=s,primary_nontie=dict(n=len(non),old_minus_ordinary=average(non)),all_disputed=dict(n=len(main)+len(non),new_minus_ordinary=(x['n']*x['policies']['ordinary']['delta_self']+sum(non))/(len(main)+len(non))),practice=fit['practice'],meta=dict(docs={n:sha(P/n) for n in ('MODEL.md','PROTOCOL.md','results429.py')},audited=sha(o/'audit.json'),native_wall_seconds=v['wall'],selection_cpu_seconds=a['selection_cpu_seconds'],physical=a['physical'],count=a['counts'],roots=a['roots'],bill=a['bill'],historical_root_counts=read(P/'practice'/'bank.json')['archive_counts'],per_run_seed=read(o/'start.json')['seed']))
 save(P/'result.json',out)
 with (P/'primary_cases.tsv').open('x',encoding='utf8',newline='') as f:
  writer=csv.writer(f,delimiter='\t');writer.writerow(['source','window','track','case','root','g','base8','pre_G_T','pre_G_C','new_route','info_route','omit_route','raw_route','t8_target_net','t8_contrast_net','t9_target_net','confirm_keep','fixed_target_keep','fixed_contrast_keep','keep_new','keep_oldinfo','keep_ordinary','steps_new','held_first16_sum','held_last16_sum'])
  for r in main:
   dn,kn,steps=arm(r,'adaptive');writer.writerow([r['i'],r['w'],r['k'],r['u'],r['root'],r['g'],r['base8'],*r['g_hat'],dn,r['route']['info428'],r['route']['omit_target_value'],r['route']['raw_rehearsal'],*[t//16-2 for t in r['observed8']],r['observed9']//16-2,r['confirmation_only']['keep'],arm(r,'fixed_target')[1],arm(r,'fixed_contrast')[1],kn,arm(r,'info428')[1],arm(r,'ordinary')[1],steps,*[a0[0] for a0 in r['halves']]])
 # Deterministic first examples by source/window order, both directions/unclear if present, never used in fit.
 cases={};seen=set()
 def pick(key,test):
  for r in main:
   key0=(r['i'],r['w'],r['k'],r['u'])
   if key0 not in seen and test(r):cases[key]=r;seen.add(key0);return
 delta=lambda r,k:(arm(r,'adaptive')[1]-arm(r,k)[1])*sum(t[0] for t in r['halves'])
 pick('新选法相对旧选法改好',lambda r:delta(r,'info428')>0);pick('新选法相对旧选法改坏',lambda r:delta(r,'info428')<0)
 pick('换问错过直接反馈且影响决定',lambda r:r['route']['adaptive']==1 and r['observed8'][0]//16!=2 and arm(r,'adaptive')[1]!=arm(r,'fixed_target')[1]);pick('新选法所加的一次练习反而改坏',lambda r:delta(r,'confirm')<0)
 pick('两条路最后做了不同选择但后续打平',lambda r:arm(r,'fixed_target')[1]!=arm(r,'fixed_contrast')[1] and sum(t[0] for t in r['halves'])==0);pick('过程仍未辨别，两条路都不留',lambda r:arm(r,'fixed_target')[1]==arm(r,'fixed_contrast')[1]==0 and r['process_forecast']['winner'] is None)
 save(P/'examples.json',cases);print({k:(v['future_net'],v['contrast'],v['steps']) for k,v in x['policies'].items()},flush=True)
if __name__=='__main__':main()
