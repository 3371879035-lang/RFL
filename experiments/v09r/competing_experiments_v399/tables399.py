"""Readable aggregate + source-wise descriptive effects; all inference units remain separate."""
from pathlib import Path
from collections import Counter
import json,csv
from prepare399 import P,j,write
def avg(m,a):return m[a]/m['n']
def table(name,fields,rows):
 with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
 A=P/'run1';B=P/'sequence2';a=j(A/'readout/all.json');b=j(B/'readout/all.json');pa=j(A/'policy_replay.json');pb=j(B/'portable_replay.json');dose=j(A/'dose.json');ae=j(A/'exit.json');be=j(B/'exit.json');cfg=j(A/'start.json')['cfg'];cs=j(A/'practice_end.json');logs=[json.loads(s) for s in (A/'practice.jsonl').read_bytes().splitlines()];assert len(logs)==ae['waves'] and logs[-1]['episodes']==ae['cost']['practice']['episodes']
 out=dict(native=dict(online_seconds=ae['seconds'],total_seconds=ae['wall_seconds'],waves=ae['waves'],times=cs['marks'],native_by_phase=ae['cost'],paid_real_paths=a['cost']['episodes'],native_steps=a['cost']['steps'],public_prefix_steps=a['cost']['physical_preview_steps'],training_tickets=sum(x['tickets'] for x in logs),warm_updates_each=cfg['warm'],added_gradient_steps_each=(ae['waves']-1)//cfg['period']*cfg['updates'],B_seconds=be['seconds'],B_cost=b['cost'],per_panel_sources=cfg['sources']),source_wise={},same_place={},new_place={},timing={},training_dose={},sample_cases={'A':a['examples'],'B':b['examples']},inference_checks={'A':pa,'B':pb});rs=[];ds=[];rc=[]
 for k in ['U','T']:
  M=a['metrics'];I=M['inquiry']['blind/'+k];pre='blind/'+k+'/';data=dict(inquiry=I,practice_joint_profile=M['novel'][k],arms={},paired={});target=dict(arms={},paired={});Bmet=b['metrics'];down=dict(access=Bmet[pre+'access'],arms={},cross={},transfer={},paired={})
  for n in ['none','active','random','contrast','terminal','misbound','ind','both','follow']:
   s=M['source'][pre+n];f=M['forecast'][pre+n];data['arms'][n]=s|dict(mean_brier=avg(s,'loss'),mean_pred=avg(s,'expected'));target['arms'][n]=M['future'][pre+n]|dict(mean_brier=avg(f,'loss'),mean_lambda=avg(f,'lam'),mean_pred=avg(f,'selected_pred'),actual_selected=avg(f,'selected_actual'),mean_calibrated=avg(f,'adjusted_prediction'))
  for n in ['cal_ind','cal_none','cal_active','cal_random','natural','selected','old398','old_neural','copy_source','full_link','initial_ordinary','minute_10_ordinary','minute_20_ordinary','last_ordinary']:target['arms'][n]=M['future'][pre+n]
  for name in ['active:none','active:random','active:terminal','active:misbound','active:ind','both:active','follow:active']:
   for site,vis in [('source',data),('future',target)]:
    c=M['paired'][pre+site+'/'+name];vis['paired'][name]=c|dict(mean_brier_reduction=avg(c,'gain'))
  for key in ['cal_active:active','cal_active:cal_none','cal_active:cal_ind','cal_active:cal_random','cal_active:old398','active:old398']:target['paired'][key]=M['decision'][pre+key]
  for role in ['learned','first','random']:
   down['cross'][role]=Bmet.get(pre+'cross/'+role,{});down['cross']['delayed_'+role]=Bmet.get(pre+'delayed/'+role,{});down['transfer'][role]=Bmet.get(pre+'transfer/'+role,{})
  for key,v in Bmet.items():
   if key.startswith(pre+'target/'):down['arms'][key.split('/')[-1]]=v
   if key.startswith(pre+'compare/'):down['paired'][key.split('/')[-1]]=v
  out['same_place'][k]=data;out['new_place'][k]=target;out['timing'][k]=down;dt={};out['training_dose'][k]=dt
  for tag in ['initial','minute_10','minute_20','last']:
   z={m:dose['metrics'][k+'/'+tag+'/'+m] for m in ['active','none','random','answer_vs_none','choice_vs_random','ask']};z.update(vs_initial=dose['metrics'].get(k+'/'+tag+'/vs_initial'));dt[tag]=z
   for m in ['active','none','random']:q=z[m];ds.append(dict(history=k,checkpoint=tag,source_question=m,n=q['n'],brier=avg(q,'loss'),net=q['utility'],better=q['help'],worse=q['harm'],physical_query_steps=q['probe_steps'],repair_opportunities=q['opportunity']))
  for arm,y in data['arms'].items():rs.append(dict(history=k,location='donor',mode=arm,n=y['n'],net=y['net'],better=y['help'],worse=y['harm'],brier=y['mean_brier']))
  for arm,y in target['arms'].items():rs.append(dict(history=k,location='recipient',mode=arm,n=y['n'],net=y['net'],better=y['help'],worse=y['harm'],brier=y.get('mean_brier','')))
  for arm,y in down['arms'].items():rs.append(dict(history=k,location='downstream_recipient_vs_keep',mode=arm,n=y['n'],net=y['net'],better=y['help'],worse=y['harm'],brier=''))
  for i in cfg['sources']:
   ac=j(A/'readout'/f'{i}.json')['metrics'];bc=j(B/'readout'/f'{i}.json')['metrics'];ca=ac['paired'][pre+'source/active:none'];ct=ac['paired'][pre+'future/active:none'];ds0=dose['sources'][str(i)][k+'/last/vs_initial'];dr=bc[pre+'cross/learned'];dd=bc[pre+'compare/after:before'];rc.append(dict(history=k,source=i,local_n=ca['n'],local_answer_brier_reduction=avg(ca,'gain'),local_answer_net=ca['net'],future_answer_net=ct['net'],future_cal_vs_old=ac['decision'][pre+'cal_active:old398']['net'],ordinary_chosen=a['selection'][str(i)][k],local_dose_brier_reduction=avg(ds0,'loss_reduction'),local_dose_net=ds0['net'],downstream_distinct=dr['distinct'],downstream_oriented2=dr['oriented2'],downstream_after_before=dd['net'],downstream_chosen=b['selection'][str(i)][k]))
  out['source_wise'][k]={key:dict(positive=sum(r[key]>1e-10 for r in rc if r['history']==k),negative=sum(r[key]<-1e-10 for r in rc if r['history']==k),zero=sum(abs(r[key])<=1e-10 for r in rc if r['history']==k)) for key in ['local_answer_brier_reduction','local_answer_net','future_answer_net','local_dose_brier_reduction','local_dose_net','downstream_after_before']}
 out['selection']={'A':a['selection'],'B':b['selection']};write(P/'findings.json',out);table('blind_arms.csv',list(rs[0]),rs);table('training_dose.csv',list(ds[0]),ds);table('by_source.csv',list(rc[0]),rc)
if __name__=='__main__':main()
