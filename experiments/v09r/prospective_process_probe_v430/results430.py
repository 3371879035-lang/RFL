from pathlib import Path
import csv,gzip,hashlib,json
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent;NAMES={'selected':'V430 事前选读数','masked':'同路遮住读数（V429）','random':'同路随机选一个读数','ordinary':'普通补练（两次都练目标）','raw':'同路选读数、不校准强度','target':'固定目标、有过程读数','target_mask':'固定目标、无过程读数','contrast':'固定另一法、有过程读数','contrast_mask':'固定另一法、无过程读数','onlyconfirm':'只作最后确认（少一次）'}
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):
 with (P/n).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,allow_nan=False,indent=2)
def arm(r,k):
 if k=='onlyconfirm':return -1,r['confirmation_only']['keep'],r['cost9']
 d=0 if k in ('target','target_mask','ordinary') else 1 if k in ('contrast','contrast_mask') else r['route']['adaptive'];s=str(d);a=r['fork'][s];pr=r['process430'][s]
 out=(a['ordinary'] if k=='ordinary' else a['full'] if k in ('masked','target_mask','contrast_mask') else pr['random' if k=='random' else 'unscaled' if k=='raw' else 'choice']['keep'])
 return d,out,r['cost8'][d]+r['cost9']
def safe(x):return float(np.mean(x)) if len(x) else None
def full(rows):
 if not rows:return dict(n=0)
 n=len(rows);ii=np.arange(n);ids=np.array([r['root'] for r in rows]);src=np.array([r['i'] for r in rows]);windows=np.array([r['w'] for r in rows]);ell=np.array([[a[0] for a in r['halves']] for r in rows],float)/16;y=ell.mean(1);K=np.where(ell>0,0,np.where(ell<0,1,2));onehot=np.eye(3)[K];h0=ii[:,None];U,inv,ct=np.unique(ids,return_inverse=True,return_counts=True);A={};D={};C={};out={}
 for k in NAMES:
  v=np.array([arm(r,k) for r in rows]);D[k],A[k],C[k]=v.T
 for k in NAMES:
  ch=A['selected']-A[k];val=ch*y;srcs=np.unique(src);loo=[safe(val[src!=s]) for s in srcs] if len(srcs)>1 else []
  out[k]=dict(n=n,alt=None if k=='onlyconfirm' else int(D[k].sum()),keep=int(A[k].sum()),cost=int(C[k].sum()),utility=safe(y*A[k]),utility_halves=(ell*A[k][:,None]).mean(0).tolist(),selected_minus=safe(val),delta_equal_roots=float(np.average(val,weights=1/ct[inv])),different=int(np.count_nonzero(ch)),upgrade=int(sum(ch==1)),withdraw=int(sum(ch==-1)),better=int(sum(val>0)),worse=int(sum(val<0)),changed_equal=int(sum((ch!=0)&(val==0))),different_supported_both=int(sum(np.all(ch[:,None]*ell>0,axis=1))),different_opposed_both=int(sum(np.all(ch[:,None]*ell<0,axis=1))),delta_by_eval_half=(ch[:,None]*ell).mean(0).tolist(),delta_by_window_half=[safe(val[m]) for m in (windows<24,windows>=24)],by_source={str(s):dict(n=int(sum(src==s)),delta=safe(val[src==s])) for s in srcs},loo=[min(loo),max(loo)] if loo else None)
 assert np.array_equal(C['selected'],C['masked']) and np.array_equal(C['random'],C['masked'])
 paths=[str(r['route']['adaptive']) for r in rows];fb=[r['fork'][d] for r,d in zip(rows,paths)];study=[r['process430'][d] for r,d in zip(rows,paths)];det=[r['details430'][d] for r,d in zip(rows,paths)];Po=[np.array([v[t]['full'] for v in fb]) for t in ('r8','r9')];evidence={};p9all={};pn={}
 def metric(p):return -np.log(p[h0,K]),((p[:,None,:]-onehot)**2).sum(-1)
 for typ in ('choice','random'):
  jj=np.array([r[typ]['j'] for r in det]);obs=np.array([r[typ]['seen']['event'] for r in det]);visible=obs!=3;info=np.array([r[typ]['score'] for r in det]);pred=np.array([r[typ]['base_forecast'] for r in det]);prb=np.array([r['r8']['base'] for r in fb]);pooled=np.einsum('nk,nkm->nm',prb,pred);byK=np.take_along_axis(pred,obs[:,None,None],axis=2)[:,:,0];loggain_pre_M=np.log(byK[h0,K]/pooled[ii,obs,None]);vis_norm=pred[:,:,:3]/pred[:,:,:3].sum(2,keepdims=True);tv=.5*np.abs(vis_norm[:,0]-vis_norm[:,1]).sum(1)
  p8=np.array([r[typ]['p8'] for r in det]);p9=np.array([v[typ]['p'] for v in study]);p9all[typ]=p9;pn[typ]=jj
  inner={};gain9=None
  for tag,p,base in [('t8',p8,Po[0]),('t9',p9,Po[1])]:
   a,b=metric(p);c,d=metric(base);g=c-a
   inner[tag]=dict(masked_nll=c.mean(0).tolist(),read_nll=a.mean(0).tolist(),gain=g.mean(0).tolist(),masked_brier=d.mean(0).tolist(),read_brier=b.mean(0).tolist(),brier_gain=(d-b).mean(0).tolist(),mean_TV_read_vs_mask=safe(np.abs(p-base).sum(1)*.5),posterior_argmax_changed=int((p.argmax(1)!=base.argmax(1)).sum()))
   if tag=='t9':gain9=g.mean(1)
  corrected_u=np.array([r[typ]['change'] for r in study]);change_k=np.array([r[typ]['keep'] for r in study])-A['masked'];strong=np.log(p9[:,0]/p9[:,1])-np.log(Po[1][:,0]/Po[1][:,1]);loo=[safe(gain9[src!=s]) for s in np.unique(src)] if len(np.unique(src))>1 else []
  evidence[typ]=dict(fields={str(int(j)):int(v) for j,v in Counter(jj.tolist()).most_common()},n_readable=int(visible.sum()),event_counts=np.bincount(obs,minlength=4).tolist(),number_of_fields=int(len(set(jj))),mean_expected_info=safe(info),mean_rival_TV_visible=safe(tv),rivals_top_direction_diff=int((vis_norm[:,0].argmax(1)!=vis_norm[:,1].argmax(1)).sum()),pre_observation_log_gain_using_later_K=loggain_pre_M.mean(0).tolist(),stage=inner,missing_did_not_change=int(np.count_nonzero(~visible&(change_k==0))),final_tilt_odds_at_least_double=int((np.abs(strong)>=np.log(2)).sum()),t9_gain_by_source={str(s):safe(gain9[src==s]) for s in np.unique(src)},t9_gain_loo=[min(loo),max(loo)] if loo else None,t9_gain_equal_roots=float(np.average(gain9,weights=1/ct[inv])),mean_absolute_value_shift=safe(abs(corrected_u)),gain_by_window_half=[safe(gain9[m]) for m in (windows<24,windows>=24)])
 base_value=np.array([f['value'] for f in fb]);check={}
 for k in ('choice','random','unscaled'):
  pp=p9all[k] if k in p9all else np.array([q[k]['p'] for q in study])
  new_value=np.array([v[k]['value'] for v in study]);gain=metric(Po[1])[0]-metric(pp)[0];value_error=(ell-base_value[:,None])**2-(ell-new_value[:,None])**2
  byK=[safe(gain[K==label]) for label in range(3)]
  check[k]=dict(log_gain_by_later_K=byK,equal_class_log_gain=(safe(byK) if None not in byK else None),masked_value_MSE=((ell-base_value[:,None])**2).mean(0).tolist(),read_value_MSE=((ell-new_value[:,None])**2).mean(0).tolist(),value_MSE_reduction=value_error.mean(0).tolist(),value_change_towards_real_32=int(np.sum(np.abs(new_value-y)<np.abs(base_value-y))),value_change_away_from_real_32=int(np.sum(np.abs(new_value-y)>np.abs(base_value-y))))
 evidence['consequence_vs_decision']=check
 assert np.allclose(sum(out[k]['cost'] for k in ['selected'])/n,np.mean(C['masked']))
 def subgroup(m):
  ch=A['selected']-A['masked'];l=metric(Po[1])[0]-metric(p9all['choice'])[0]
  return dict(n=int(m.sum()),selected_readable=sum([int(r0['choice']['seen']['event']!=3) for r0,m0 in zip(det,m) if m0]),chosen_question_shows_different_direction_on_other_paid_route=sum([int(det[i]['choice']['seen']['event']<3 and rows[i]['pair_after_lock']['same_question_on_other_paid_route']['choice']<3 and det[i]['choice']['seen']['event']!=rows[i]['pair_after_lock']['same_question_on_other_paid_route']['choice']) for i in ii[m]]),selected_vs_mask_changed=int(np.count_nonzero(ch[m])),selected_vs_mask_net=safe((ch*y)[m]),selected_vs_mask_K_log_gain=safe(l[m]))
 same=np.array([r['pair_after_lock']['equal_terminal'] for r in rows]);diffobs=np.array([r['pair_after_lock']['different_public_obs_on_aligned_steps'] for r in rows]);pri=np.array([r['process_forecast']['winner'] is not None for r in rows]);support=np.array([p9all['choice'][i].argmax() for i in ii])
 return dict(n=n,roots=len(U),source_count=len(np.unique(src)),K_by_half=[np.bincount(K[:,j],minlength=3).tolist() for j in (0,1)],two_K_labels_agree=int(sum(K[:,0]==K[:,1])),algorithms=out,evidence=evidence,selected_vs_random_same_field=int((pn['choice']==pn['random']).sum()),selected_minus_random_final_K_log_gain=(metric(p9all['random'])[0]-metric(p9all['choice'])[0]).mean(0).tolist(),upstream_status=dict(Counter(r['process_status'] for r in rows)),subgroups={'all':subgroup(ii>=0),'same_terminals_and_score':subgroup(same),'same_terminals_but_different_aligned_observation':subgroup(same&diffobs),'distinct_terminals_or_score':subgroup(~same),'upstream_process_hypothesis_supported':subgroup(pri),'upstream_undecided':subgroup(~pri)})
def main():
 o=P/'blind1';au=read(o/'audit.json');ex=read(o/'exit.json');assert au['complete'] and au['native']==sha(o/'exit.json') and au['code']==sha(P/au['auditor']);rows=[]
 for i in range(8):
  f=o/f'verified_{i}.json.gz';assert sha(f)==au['workers'][i]['sha']
  with gzip.open(f,'rt',encoding='utf8') as h:rows+=json.load(h)
 main=[r for r in rows if r['stratum']==1];side=[r for r in rows if r['stratum']==2];T=[r for r in main if r['tie']];S=[r for r in side if r['tie']];assert len(T)+len(S)==au['counts']['paired_extra'];p,s=full(T),full(S)
 def overall(rs,rr):
  others=[r for r in rs if not r['tie']];total=sum((r['before']['old']-r['before']['ordinary'])*sum(h[0] for h in r['halves'])/32 for r in others);return dict(n=len(rs),nontie=len(others),non_tie_old_minus_ordinary=None if not others else total/len(others),selected_minus_ordinary_all=(rr['n']*rr['algorithms']['ordinary']['selected_minus']+total)/len(rs))
 save('result.json',dict(complete=True,primary=p,secondary=s,all_disputes=overall(main,p),all_sampled_agreements=overall(side,s),fit=read(P/'cal'/'fit.json'),training=read(P/'fit'/'network.json'),audit=au,native_wall=ex['wall'],code=sha(P/'results430.py')))
 with (P/'primary_cases.tsv').open('x',encoding='utf8',newline='') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['source','window','track','case','root','task_goal','route','feature_0_based','lag','channel_1_based','event_0down_1equal_2up_3missing','pre_Pactual_if_good','pre_Pactual_if_harm','pre_Pactual_if_tied','terminal8','terminal9','P9_good_mask','P9_good_read','value_mask','value_read','keep_mask','keep_read','keep_random','keep_ordinary','practice_steps','held_sum_16a','held_sum_16b'])
  for r in T:
   d=str(r['route']['adaptive']);det=r['details430'][d]['choice'];v=r['process430'][d]['choice'];b=r['fork'][d];m=det['seen']['event'];j=det['j'];w.writerow([r['i'],r['w'],r['k'],r['u'],r['root'],r['g'],d,j,j//8+1,j%8+1,m,*np.array(det['base_forecast'])[:,m],r['observed8'][int(d)],r['observed9'],b['r9']['full'][0],v['p'][0],b['value'],v['value'],b['full'],v['keep'],arm(r,'random')[1],arm(r,'ordinary')[1],arm(r,'selected')[2],*[h[0] for h in r['halves']]])
 cases={};used=set();delta=lambda r:(arm(r,'selected')[1]-arm(r,'masked')[1])*sum(h[0] for h in r['halves'])
 def pick(n,c):
  for r in T:
   key=(r['i'],r['w'],r['k'],r['u'])
   if key not in used and c(r):cases[n]=r;used.add(key);return
 pick('读到过程后改好',lambda r:delta(r)>0);pick('读到过程后改坏',lambda r:delta(r)<0);pick('改变决定，两批合计打平',lambda r:arm(r,'selected')[1]!=arm(r,'masked')[1] and delta(r)==0);pick('看到中途现象但没有改决定',lambda r:arm(r,'selected')[1]==arm(r,'masked')[1] and r['details430'][str(r['route']['adaptive'])]['choice']['seen']['event'] in (0,2));pick('没有共同读数，保留原判断',lambda r:r['details430'][str(r['route']['adaptive'])]['choice']['seen']['event']==3);save('examples.json',cases)
 print(p['n'],{k:(v['utility'],v['keep'],v['cost']) for k,v in p['algorithms'].items()},p['evidence']['choice']['stage']['t9'],flush=True)
if __name__=='__main__':main()
