from data439 import *
from field439 import NAMES,describe,WHOLE
def main():
 o=H/'field';audit=rd(o/'read.json');rows=[]
 for v in audit['shards']:
  f=o/f"rows_{v['i']}.json.gz";assert v['sha']==dig(f)
  with gzip.open(f,'rb') as h:rows+=json.load(h)
 N=len(rows);id,inv,ct=np.unique([r['root'] for r in rows],return_inverse=True,return_counts=True);M=len(id);wt=1/ct[inv];dr=np.random.default_rng(43927778).integers(0,M,(2800,M))
 def broad(x):
  a=np.asarray(x,float)
  return np.broadcast_to(a[:,None] if a.ndim==1 else a,(N,2))
 def calc(x,mask,interval):
  a=broad(x);m=broad(mask);den=(m.mean(1)*wt);num=(a*m).mean(1)*wt
  if not den.sum():return None
  mn=float(num.sum()/den.sum())
  if not interval:return mn
  n=np.bincount(inv,weights=num)[dr].sum(1);d=np.bincount(inv,weights=den)[dr].sum(1);ok=d>0;return [mn,*map(float,np.quantile(n[ok]/d[ok],[.025,.975]))]
 def mean(x,mask=1):return calc(x,mask,False)
 def ci(x,mask=1):return calc(x,mask,True)
 def rr(k):return np.array([[rep[k] for rep in r['reps']] for r in rows])
 Y=np.array([r['held'] for r in rows]);eff=np.zeros((N,4,2));eff[:,1:]=D[Y].mean(1);one=np.eye(3)[EFFECT[Y]].mean(1);index=np.arange(N)[:,None];cache={};pol={}
 def brier(p,h):return (p*p-2*p*h).sum(-1)+1
 for nm in NAMES:
  def get(k):return np.array([[s['arms'][nm][k] for s in a['reps']] for a in rows])
  a=get('act');v=get('nom');C=get('total');iq=get('iq');hh=eff[index,a];G=hh[:,:,0]-hh[:,:,1];A=np.maximum(0,1-C/128)*G;cache[nm]=dict(C=C,A=A,G=G,act=a,nom=v,iq=iq,fo=get('p'),extra=get('extra'),common=get('common'))
  pol[nm]=dict(area128=mean(A),net=mean(G),new_goal=mean(hh[:,:,0]),collateral=mean(hh[:,:,1]),steps=mean(C),maximum_steps=int(C.max()),common_steps=mean(get('common')),extra_steps=mean(get('extra')),keep_rate=mean(a!=0),useful=mean((a!=0)&(G>0)),adverse=mean((a!=0)&(G<0)),tickets=dict(Counter(describe(int(j)) for j in iq.ravel())),type_counts=[int((iq==0).sum()),int(((iq>0)&(iq<WHOLE)).sum()),int((iq>=WHOLE).sum())],available_at={str(t):mean(np.where(C<=t,G,0)) for t in (32,48,64,80,96,112,128)})
  preact=get('if_final_read_hidden');pg=eff[index,preact];pg=pg[:,:,0]-pg[:,:,1];chg=preact!=a;pol[nm]['final_whole_feedback']=dict(changed_keep=int(chg.sum()),stopped=int(((preact!=0)&(a==0)).sum()),enabled=int(((preact==0)&(a!=0)).sum()),net_help_tie_hurt=[int((chg&(G>pg+1e-12)).sum()),int((chg&(abs(G-pg)<=1e-12)).sum()),int((chg&(G<pg-1e-12)).sum())],net_vs_hide_final=ci(G-pg))
 ca=cache['adaptive'];cm=cache['extra_hidden'];cd=cache['direct'];cp=cache['pre_receipt'];loc=(ca['iq']>0)&(ca['iq']<WHOLE);ordinary=ca['iq']>=WHOLE;buy=ca['iq']>0
 def comp(a,b,mask=1):
  x=cache[a];y=cache[b];g=x['G']-y['G'];m=broad(mask).astype(bool);changed=m&(x['act']!=y['act']);return dict(area=ci(x['A']-y['A'],mask),net=ci(g,mask),steps=ci(x['C']-y['C'],mask),changed_question=int((m&(x['iq']!=y['iq'])).sum()),changed_nom=int((m&(x['nom']!=y['nom'])).sum()),changed_act=int(changed.sum()),net_help_tie_hurt_on_changed=[int((changed&(g>1e-12)).sum()),int((changed&(abs(g)<=1e-12)).sum()),int((changed&(g< -1e-12)).sum())])
 contrasts={a+'__'+b:comp(a,b) for a,b in [('adaptive','direct'),('adaptive','old_ordinary'),('adaptive','more_ordinary'),('adaptive','only_ordinary'),('adaptive','pre_receipt'),('adaptive','extra_hidden'),('direct','old_ordinary'),('forced_local','direct'),('more_ordinary','direct')]}
 groups={}
 for key,mask in [('local',loc),('extra_whole',ordinary),('skip',~buy),('any_extra',buy)]:
  groups[key]=dict(pairs=int(mask.sum()),area_vs_direct=ci(ca['A']-cd['A'],mask),net_vs_direct=ci(ca['G']-cd['G'],mask),area_vs_without_read=ci(ca['A']-cm['A'],mask),step_delta_vs_direct=ci(ca['C']-cd['C'],mask))
 # Paid feedback has two roles. One changes the query; one changes the whole action after the query.
 y0=rr('y');p0=rr('cost');rh=rr('rhash');samebill=p0[:,0]==p0[:,1];samesign=y0[:,0]==y0[:,1];samefirst=rh[:,0]==rh[:,1];rtchange=ca['iq'][:,0]!=ca['iq'][:,1];assert not (samefirst&samebill&rtchange).any()
 sameq=ca['iq']==cp['iq'];assert np.all(ca['act'][sameq]==cp['act'][sameq]);rankdiff=~sameq
 def counts(mask):return dict(cases=int(mask.sum()),question_changed=int((rtchange&mask).sum()),pre_question_changed=int(((cp['iq'][:,0]!=cp['iq'][:,1])&mask).sum()))
 tsig=rr('terminal_sig');sameterm=(tsig[:,0]==tsig[:,1]).all(1)
 natural=dict(total=counts(np.ones(N,bool)),different_own_receipt_same_cost=counts(~samefirst&samebill),different_summary_same_net_code_and_cost=counts(~samefirst&samebill&samesign),different_process_same_all_terminal_bits_and_lengths=counts(~samefirst&sameterm),identical_summary_and_cost=counts(samefirst&samebill))
 for m in (samebill,):
  assert np.all(cp['iq'][m,0]==cp['iq'][m,1])
 focus=rr('focus')-1;tgt=one[index,focus];be=rr('before');af=rr('after');bl=brier(be,tgt)-brier(af,tgt);match=ca['nom']!=cd['nom'];adv=ca['A']-cd['A'];heldDiff=ca['G']-cd['G'];pred=rr('pred_adv')
 outcome={}
 for label,mask in [('all',np.ones((N,2),bool)),('extra',buy),('local',loc),('whole',ordinary)]:
  hmean=lambda a:mean(a,mask)
  outcome[label]=dict(count=int(mask.sum()),before_forecast_nom_changes=hmean(rr('alt_nom_prob')),actual_nom_change_rate=hmean(match),forecast_area_adv=hmean(pred),actual_area_adv=ci(adv,mask),brier_improvement=ci(bl,mask),hplus_minus_modal_forecasts_differ=hmean(rr('argmax_diff')),mean_TV=hmean(rr('forecast_tv')))
 # Contrast conditional candidates/confirmations, not just endpoints.
 none=np.all(eff[:,1:]==0,axis=(1,2));allraw=np.all(D[Y]==0,axis=(1,2,3));options=(eff[:,1:,0]-eff[:,1:,1]);net0=(D[Y][:,:,:,0]-D[Y][:,:,:,1]);mixed=np.any((net0.min(1)<0)&(net0.max(1)>0),axis=1)
 pipeline=dict(no_change_for_any_candidate_on_all_48=int(allraw.sum()),all_three_zero_mean=int(none.sum()),at_least_one_positive_mean=int((options.max(1)>0).sum()),same_candidate_mixed=int(mixed.sum()),changed_question_from_seeing_first=int(rankdiff.sum()),area_on_changed_query=ci(ca['A']-cp['A'],rankdiff),changed_nom_after_bought=int(match.sum()),changed_act_after_bought=int((ca['act']!=cm['act']).sum()),purchased_local_cases=int(loc.any(1).sum()),purchased_any_cases=int(buy.any(1).sum()))
 detail={k:comp('adaptive','old_ordinary',np.array([r['src'][1]==k for r in rows])) for k in 'UT'}
 # Illustrations are not estimates: first qualifying record in the archived order; compare exact same initial evidence.
 ex={}
 for label,mask in [('local_help',loc&(heldDiff>1e-12)),('local_hurt',loc&(heldDiff< -1e-12)),('extra_whole_help',ordinary&(heldDiff>1e-12)),('changed_first_test_and_help',rankdiff&(ca['G']>cp['G'])),('different_receipt_changes_query_same_cost',broad((~samefirst)&samebill&rtchange)>0)]:
  ij=np.argwhere(mask)
  if len(ij):
   i,j=map(int,ij[0]);r=rows[i];s=r['reps'][j];ex[label]=dict(root=r['root'],src=r['src'],run=j,first_practice_candidate=r['v0'],first_y=s['y'],first_cost=s['cost'],choices=[describe(rp['arms']['adaptive']['iq']) for rp in r['reps']],vs_before=describe(s['arms']['pre_receipt']['iq']),prior_prediction=s['before'],after_prediction=s['after'],measurement_probability_if_worse_tie_better=s['if_effect'],arms={nm:{k:z for k,z in s['arms'][nm].items() if k!='p'} for nm in ('adaptive','direct','extra_hidden','old_ordinary')},net_adv_vs_direct=float(heldDiff[i,j]),area_adv_vs_direct=float(adv[i,j]))
 diagnostic={}
 for nm in ('direct','old_ordinary'):
  other=cache[nm];w1=1-ca['C']/128;w2=1-other['C']/128;dg=ca['G']-other['G']
  diagnostic[nm]={'retained_whole_component':mean(w1*dg),'availability_time_component':mean((w1-w2)*other['G'])}
  assert abs(sum(diagnostic[nm].values())-mean(ca['A']-other['A']))<1e-12
 old=cache['old_ordinary']['fo'];new=cd['fo'];held_dist=one[:,None,:,:];diagnostic['common_forecast_new_vs_strong_Brier_gain']=ci((brier(old,held_dist)-brier(new,held_dist)).mean(2))
 diagnostic['predicted_minus_realized_gain_on_bought']=ci(pred-adv,buy)
 sel=rd(H/'fit'/'lock.json');hist=rd(H/'arrays'/'ready.json');now=rd(o/'done.json');train=rd(H/'practice'/'done.json')
 res=dict(cases=N,roots=M,paired_sequences=2*N,hold_per_case=48,history={key:z for key,z in hist.items() if key!='parts'},historical_sources={tag:sum(p['n'] for p in hist['parts'] if p['corpus']==tag) for tag in set(p['corpus'] for p in hist['parts'])},fit=sel,policies=pol,comparisons=contrasts,groups=groups,natural_first_receipt=natural,forecasts=outcome,pipeline=pipeline,domains=detail,examples=ex,readback=audit,native=dict(new_practice_seconds=train['utc']-rd(H/'practice'/'start.json')['utc'],field_seconds=now['utc']-rd(o/'start.json')['utc'],field_counts=dict(sum((Counter(w['counts']) for w in now['workers']),Counter())),practice_counts=dict(sum((Counter(w['ct']) for w in train['workers']),Counter()))),evaluation=dig(__import__('pathlib').Path(__file__)))
 import csv
 curvefile=H/'budget_curve.csv'
 with curvefile.open('x',encoding='utf-8',newline='') as ff:
  writer=csv.writer(ff);writer.writerow(['policy','available_environment_steps','fraction_completed_verification','available_net_gain'])
  for nm in NAMES:
   s=cache[nm];ar0=[]
   for tm in range(129):
    met=s['C']<=tm;val=mean(met*s['G']);writer.writerow([nm,tm,mean(met),val]);ar0.append(val)
   assert abs(np.mean(ar0[:128])-pol[nm]['area128'])<1e-12
 res['diagnosis']=diagnostic;res['budget_curve_sha']=dig(curvefile);wr(H/'result.json',res);print(enc(dict(n=N,roots=M,choices=pol['adaptive']['type_counts'],direct=contrasts['adaptive__direct'],old=contrasts['adaptive__old_ordinary'],first=natural,read=contrasts['adaptive__extra_hidden'])),flush=True)
if __name__=='__main__':main()

