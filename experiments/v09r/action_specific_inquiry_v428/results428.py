from pathlib import Path
import numpy as np, math, json, gzip,hashlib
from collections import Counter
P=Path(__file__).resolve().parent
AR=['adaptive','fixed_target','fixed_contrast','coin','untrained_info','self_masked','fixed_masked','ordinary','self_ordinary','self_raw','self_jointread','old427_paid4','two_old','two_ordinary']
def read(p):return json.loads(p.read_bytes())
def save(p,d):
 with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,allow_nan=False,indent=2)
def arm(r,n):
 d=r['route'].get(n,r['route']['adaptive'] if n in ('self_masked','self_ordinary','self_raw','self_jointread') else 0)
 v=r['fork'][str(d)]
 act=(r['before']['ordinary' if n=='two_ordinary' else 'old'] if n.startswith('two_') else v['masked'] if n in ('self_masked','fixed_masked') else v['ordinary'] if n in ('ordinary','self_ordinary') else v['unshrunk'] if n=='self_raw' else v['full'])
 if n=='self_jointread':act=r['jointread'][str(d)]['keep']
 if n=='old427_paid4':act=int(r['old427_paid4']>0)
 return d,v,act
def pack(rr):
 if not rr:return dict(n=0)
 n=len(rr);hh=np.array([r['halves'] for r in rr])/16;yy=hh.mean(1);src=np.array([r['i'] for r in rr]);ids=np.array([r['root'] for r in rr]);_,j,cc=np.unique(ids,return_inverse=True,return_counts=True);K=np.where(hh[:,:,0]>0,0,np.where(hh[:,:,0]<0,1,2));iy=np.arange(n)[:,None];P1=K[:,0];P2=K[:,1]
 u=np.array([r['g'] for r in rr]);b8=np.array([r['base8'] for r in rr]);cho=np.array([r['route']['adaptive'] for r in rr]);basevar=np.array([len(set(r['routes_by_base']))>1 for r in rr]);gc=np.array([r['gain_at_b'] for r in rr]);est=np.array([r['expected_cost'] for r in rr]);pdelta=np.array([r['prediction_diff'] for r in rr]);tab={};tests={};acts={};policy_net={};v8={};v9={}
 for key in AR:
  sel=[arm(r,key) for r in rr];opts=np.array([v[0] for v in sel]);fb=[v[1] for v in sel];A=np.array([v[2] for v in sel]);acts[key]=A;cost8=np.array([r['cost8'][d] for r,d in zip(rr,opts)]);cost9=np.array([r['cost9'] for r in rr]);cos=0 if key.startswith('two_') else int(cost8.sum()+cost9.sum());pol=A[:,None]*yy;policy_net[key]=pol[:,0]
  tab[key]=dict(n=n,contrast=(0 if key.startswith('two_') else int(opts.sum())),keep=int(A.sum()),future_net=float(pol[:,0].mean()),components=pol.mean(0).tolist(),extra_steps=cos,mean_steps=float(cos/n))
  if key not in AR[:5]:continue
  def measured(stage):
   ps={k:np.array([a[stage][k] for a in fb]) for k in ('before','base','score_base','full')};los={k:-np.log(p[iy,K]) for k,p in ps.items()};sp=los['score_base']-los['full'];return los,sp
  l8,g8=measured('r8');l9,g9=measured('r9');v8[key]=g8;v9[key]=g9
  stats={};codes=np.array([r0['r8']['code'] for r0 in fb]);outs=np.array([r0['r9']['code'] for r0 in fb]);strong=np.array([-1 if r0['strong'] is None else r0['strong'] for r0 in fb]);pos=strong>=0;lr=np.array([r0['lr_action'] for r0 in fb]);hits=(strong[:,None]==K)&pos[:,None]
  for idx in (0,1):
   others=np.where(1-strong==K[:,idx],1,0)*pos;stats['half'+str(idx+1)]=dict(same=int(hits[:,idx].sum()),opposite=int(others.sum()),zero=int((pos&(K[:,idx]==2)).sum()))
  stats.update(named=int(pos.sum()),unclear=int((~pos).sum()),named_benefit=int((strong==0).sum()),named_harm=int((strong==1).sum()),named_with_both_identical=int((pos&((codes%16//4)==(codes%4))&((outs%16//4)==(outs%4))).sum()))
  tests[key]=dict(real_signed_vs_endpoint_log_gain8=g8.mean(0).tolist(),actual_gain8_per_40_steps=(40*g8.sum(0)/cost8.sum()).tolist(),real_log_gain9=g9.mean(0).tolist(),expected8=float(np.mean(gc[np.arange(n),opts])),realized8_steps=int(cost8.sum()),confirmation9_steps=int(cost9.sum()),endpoints_different_8=int(((codes%16//4)!=(codes%4)).sum()),endpoints_different_9=int(((outs%16//4)!=(outs%4)).sum()),signed_nonzero_8=int((codes//16!=2).sum()),signed_nonzero_9=int((outs//16!=2).sum()),both_score_zero=int(((codes//16==2)&(outs//16==2)).sum()),K_logloss_stage8={k:v.mean(0).tolist() for k,v in l8.items()},K_logloss_stage9={k:v.mean(0).tolist() for k,v in l9.items()},attribution=stats)
 A=acts['adaptive'];oo=policy_net['adaptive']
 for k in AR:
  diff=oo-policy_net[k];changed=A!=acts[k];d=A-acts[k];by={str(i):dict(n=int((src==i).sum()),delta=float(diff[src==i].mean())) for i in np.unique(src)}
  tab[k].update(self_minus=float(diff.mean()),equal_roots=float(np.average(diff,weights=1/cc[j])),changed=int(changed.sum()),better=int((diff>0).sum()),worse=int((diff<0).sum()),tied=int((changed&(diff==0)).sum()),halves=(d[:,None]*hh[:,:,0]).mean(0).tolist(),by_source=by,leave_one_source_out_range=[float(min(diff[src!=i].mean() for i in np.unique(src))),float(max(diff[src!=i].mean() for i in np.unique(src)))] if len(np.unique(src))>1 else None)
  if k in tests:tests[k]['self_minus_gain8']= (v8['adaptive']-v8[k]).mean(0).tolist()
 show=np.column_stack((v8['fixed_target'].mean(1),v8['fixed_contrast'].mean(1)));best=np.sign(show[:,0]-show[:,1]);pred=np.where(cho==0,1,-1);basecon=[]
 for b in range(4):
  ok=b8==b;basecon.append(dict(b=b,n=int(ok.sum()),chose_contrast=int(cho[ok].sum())))
 dec={'method_minus_own_mask':float((oo-policy_net['self_masked']).mean()),'fixed_minus_own_mask':float((policy_net['fixed_target']-policy_net['fixed_masked']).mean()),'selection_mask_effect':float((policy_net['self_masked']-policy_net['fixed_masked']).mean())}
 dec['extra_witness_difference']=dec['method_minus_own_mask']-dec['fixed_minus_own_mask'];assert np.isclose(dec['selection_mask_effect']+dec['extra_witness_difference'],tab['fixed_target']['self_minus'])
 val=K[:,0]==K[:,1];process_good=np.array([r['process_status'].startswith('supports') for r in rr])
 return dict(n=n,numeric_roots=int(len(cc)),sources=len(np.unique(src)),K_counts_by_half=[np.bincount(K[:,h],minlength=3).tolist() for h in range(2)],K_halves_agree=int(val.sum()),decision=tab,evidence=tests,stages=dec,selection=dict(first_actual_base_by_choice=basecon,source_conditional_menu_varies_by_base=int(basevar.sum()),adaptive_departs_from_target=int(cho.sum()),adaptive_departs_from_raw_info=int(sum(r['route']['adaptive']!=r['route']['untrained_info'] for r in rr)),adaptive_departs_from_coin=int(sum(r['route']['adaptive']!=r['route']['coin'] for r in rr)),selects_expost_more_informative_on_mean_two_blocks=int((best==pred).sum()),selects_expost_less_informative=int((best==-pred).sum()),two_queries_equal=int((best==0).sum()),mean_predicted_target_minus_contrast=float(pdelta.mean()),mean_realized_target_minus_contrast_per40=(40*v8['fixed_target'].sum(0)/tests['fixed_target']['realized8_steps']-40*v8['fixed_contrast'].sum(0)/tests['fixed_contrast']['realized8_steps']).tolist(),previous_process_supported=int(process_good.sum())),actual_total_extra_all_started=dict(self=tab['adaptive']['extra_steps'],ordinary=tab['ordinary']['extra_steps']))
def main():
 o=P/'blind1';au=read(o/'audit.json');rr=[]
 for i in range(8):
  f=o/f'verified_{i}.json.gz';assert hashlib.sha256(f.read_bytes()).hexdigest()==au['workers'][i]['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:rr+=json.load(g)
 M=[r for r in rr if r['stratum']==1];S=[r for r in rr if r['stratum']==2];T=[r for r in M if r['tie']];E=[r for r in S if r['tie']];assert len(T)+len(E)==au['counts']['paired_extra'] and len(M)==au['counts']['primary'] and len(S)==au['counts']['secondary'];x=pack(T);s=pack(E)
 def coarse(group,t):
  other=[r for r in group if not r['tie']];og=sum((r['before']['old']-r['before']['ordinary'])*sum(v[0] for v in r['halves'])/32 for r in other)
  return dict(n=len(group),non_tie=len(other),non_tie_old_minus_ordinary=(og/len(other) if other else None),method_minus_ordinary_all=(og+t['decision']['ordinary']['self_minus']*t['n'])/len(group))
 b=read(o/'exit.json');result=dict(primary_ties=x,secondary_ties=s,all_disputes=coarse(M,x),all_sampled_agreements=coarse(S,s),audit=au,fit=read(P/'fit'/'model.json'),native_wall=b['wall'])
 save(P/'result.json',result)
 # Examples chosen only for illustrating a route, not for counting effects.
 first=lambda rows:next(iter(rows),None)
 def compare(r,control='self_masked'):return arm(r,'adaptive')[2]-arm(r,control)[2]
 def dval(r):return compare(r)*sum(z[0] for z in r['halves'])
 labels={'first_contrast_with_nonzero_target_specific_evidence':first(r for r in T if r['route']['adaptive']==1 and abs(arm(r,'adaptive')[1]['r8']['specific_log_odds'])>.01),'first_new_action_improved':first(r for r in T if dval(r)>0),'first_new_action_worse':first(r for r in T if dval(r)<0),'first_changes_without_longrun_difference':first(r for r in T if compare(r) and not dval(r)),'first_selected_contrast_but_specific_evidence_undecided':first(r for r in T if r['route']['adaptive']==1 and arm(r,'adaptive')[1]['strong'] is None)}
 save(P/'examples.json',labels);print(dict(primary=len(T),secondary=len(E),actions={k:(a['keep'],a['future_net']) for k,a in x['decision'].items()}))
if __name__=='__main__':main()
