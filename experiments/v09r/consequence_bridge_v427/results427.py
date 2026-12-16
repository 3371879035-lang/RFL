from pathlib import Path
import sys,gzip,json,math,hashlib
import numpy as np
from collections import Counter
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def write(p,o):
 with p.open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)
def comparison(rr):
 if not rr:return {}
 ha=np.array([r['actual_sums'] for r in rr])/16;v=ha.mean(1);src=np.array([r['i'] for r in rr]);ids=np.array([r['root'] for r in rr]);_,ii,nn=np.unique(ids,return_inverse=True,return_counts=True);allact={k:np.array([r['decision']['keep'][k] for r in rr]) for k in rr[0]['decision']['keep']};ans={}
 for k,a in allact.items():
  ar=allact['full'];d=ar-a;gg=d*v[:,0];cc=d!=0;pred=a[:,None]*v
  ans[k]=dict(kept=int(a.sum()),net_and_components=pred.mean(0).tolist(),new_minus=float(gg.mean()),new_minus_equal_root=float(np.average(gg,weights=1/nn[ii])),changed=int(cc.sum()),new_adds=int((d>0).sum()),new_drops=int((d<0).sum()),better=int((gg>0).sum()),worse=int((gg<0).sum()),equal_if_changed=int((cc&(gg==0)).sum()),new_minus_halves=(d[:,None]*ha[:,:,0]).mean(0).tolist(),by_source={str(i):dict(n=int((src==i).sum()),delta=float(gg[src==i].mean())) for i in np.unique(src)})
 return ans
def belief(rr):
 if not rr:return {}
 cells=np.arange(80);full_be=[];flags=[];pairloss=[];outcome=[];bits=[];groups=[];half=[];hcheck=Counter();shifts=[];discr=[];conf=Counter();agreements=Counter();calc_by_h=[];cats=[];price=[];before_events=[];oracle=[]
 for r in rr:
  a=r['decision'];b=a['bridge'];p=r['prospect'];k0=np.array(p['prior_K']);pred=np.array(p['witness_by_K']);obs=a['receipt'];sgn=obs//16;tc=obs%16//4;td=obs%4;visible=tc!=td;pool=k0@pred;pms=r['masked_prospect'];q0=np.array(pms['prior_K']);qpred=np.array(pms['witness_by_K']);qpool=q0@qpred;weight=float(pool[obs]);h=r['H'];wh=b['winner'];yc=np.array(r['actual_sums'])[:,0];K=np.where(yc>0,0,np.where(yc<0,1,2));ak=np.array(b['after_facts']);ask=np.array(b['after_score']);op=ak if wh is not None else ask
  # What share of possible test receipts, under the sealed probabilities, could cross the decision threshold?
  mask=np.zeros(80,bool);sgscores=pool.reshape(5,16).sum(1)
  for z in np.flatnonzero(pool>0):
   l=pred[:,z];ls=pred[:,16*(z//16):16*(z//16)+16].sum(1);ks=k0*ls;ks/=ks.sum();kz=k0*l;kz/=kz.sum();w=int(kz.argmax());lr=np.log(kz[0]/kz[1])-np.log(ks[0]/ks[1]);mask[z]=w<2 and kz[w]>.5 and (lr if w==0 else -lr)>=np.log(2)
  assert bool(mask[obs])==(wh is not None)
  discr.append([mask.any(),pool@mask,.5*np.abs(pred[0]-pred[1]).sum()]);price.append(r['short_cost'])
  pred_none=pool.reshape(5,4,4).diagonal(axis1=1,axis2=2).sum();before_events.append([pred_none,float(not visible)])
  if h is not None:hcheck['named']+=1;hcheck['same' if h==r['verified_H'] else 'unknown' if r['verified_H']==2 else 'opposite']+=1
  if wh is not None:
   conf['supported_as_'+str(wh)]+=1;conf['when_process_named']+=int(h is not None);conf['prior_3way_winner_changed']+=int(ask.argmax()!=wh);conf['previously_opposite_named']+=int(ask.argmax()==1-wh)
   for j,kt in enumerate(K):conf[f'half{j+1}_'+('agrees' if kt==wh else 'zero' if kt==2 else 'opposite')]+=1
  if a['net']==0:agreements['score_tie']+=1;agreements['score_tie_but_endpoints_differ']+=int(visible)
  agreements['endpoints_identical']+=int(not visible);agreements['K_halves_same']+=int(K[0]==K[1]);agreements['K_halves_opposite']+=int(set(K)=={0,1})
  pr=np.stack([k0,ask,ak,op,np.asarray(a['masked_process']['after_facts'])]);logloss=-np.log(pr[:,K]);br=np.mean(((pr[:,None,:]-np.eye(3)[K])**2).sum(2),axis=1)
  full_be.append(logloss);flags.append(br);pairloss.append([-np.log(weight),-np.log(qpool[obs]),-np.log(weight/sgscores[sgn])])
  oracle.append([-np.log(pred[kt,obs]) for kt in K]);shifts.append([b['raw_shift'],b['delta'],a['value']['full']-a['value']['old_process']]);calc_by_h.append(h is not None)
  cats.append([int(wh is not None),int(visible),int(a['keep']['full']!=a['keep']['old_process'])])
 fo=np.array(full_be);bx=np.array(flags);pa=np.array(pairloss);up=np.array(cats,dtype=bool);disc=np.array(discr);sf=np.array(shifts);pp=np.array(price);hw=np.array(calc_by_h);ob=np.mean(before_events,0)
 def sc(v):
  if not v.any():return None
  return dict(n=int(v.sum()),K_logloss={s:fo[v,i].mean(0).tolist() for i,s in enumerate(['before_third','score_only','all_facts_raw','gated','facts_masking_process'])},K_brier=dict(zip(['before_third','score_only','all_facts_raw','gated','facts_masking_process'],bx[v].mean(0).tolist())),witness_logloss_observed_full=float(pa[v,0].mean()),witness_logloss_mask_H=float(pa[v,1].mean()),witness_conditional_logloss_given_score=float(pa[v,2].mean()),diagnostic_witness_logloss_given_future_K=np.asarray(oracle)[v].mean(0).tolist())
 return dict(n=len(rr),distinct_numeric_roots=len(set(r['root'] for r in rr)),independent_sources=len(set(r['i'] for r in rr)),n_pre_possible_to_cross=int(disc[:,0].sum()),predicted_number_crossings=float(disc[:,1].sum()),mean_predicted_crossing_rate=float(disc[:,1].mean()),mean_total_variation_Kplus_vs_Kminus=float(disc[:,2].mean()),actual_named=int(up[:,0].sum()),actual_undecided=int((~up[:,0]).sum()),third_step_total=int(pp.sum()),terminal_identical_predicted_and_real=ob.tolist(),H_verification=dict(hcheck),consequence_counts=dict(conf),facts=dict(agreements),shift_abs_mean_all=np.abs(sf).mean(0).tolist(),all=sc(np.ones(len(rr),bool)),gated=sc(up[:,0]),process_was_named=sc(hw),terminal_changed=sc(up[:,1]))
def witness_split(rr):
 if not rr:return {}
 ls=[];beta=[];pre=[];counts=Counter()
 for r in rr:
  a=r['decision'];b=a['bridge'];z=a['receipt'];sr=z//16;bb=z%16//4;ee=z%4;card=r['prospect'];p=np.asarray(card['prior_K']);tab=np.asarray(card['witness_by_K']).reshape(3,5,4,4)
  def cond(v):
   t=p*v;return t/t.sum()
  pc=cond(tab[:,sr,bb,:].sum(-1));ps=np.array(b['after_score']);pf=np.array(b['after_facts']);hs=np.array(r['actual_sums'])[:,0];K=np.where(hs>0,0,np.where(hs<0,1,2))
  ls.append([-np.log(s[K]) for s in [ps,pc,pf]]);logod=lambda s:np.log(s[0]/s[1]);bchg=logod(pc)-logod(ps);echg=logod(pf)-logod(pc);assert np.isclose(bchg+echg,b['log_extra_odds']);beta.append([bchg,echg])
  if b['winner'] is not None:
   counts['named']+=1;counts['equal_endpoints']+=int(bb==ee);counts['base_abs_log_odds_at_least_as_large']+=int(abs(bchg)>=abs(echg));counts['target_adds_no_new_odds_given_score_and_base']+=int(abs(echg)<1e-9)
  if r['H'] is not None:counts['H_named']+=1;counts['both_named']+=int(b['winner'] is not None);counts['H_named_with_additional_action_change']+=int(a['keep']['full']!=a['keep']['old_process'])
  ds=a['keep']['full']-r['pre3keep']['full'];do=a['keep']['ordinary']-r['pre3keep']['ordinary'];dd=a['keep']['old_process']-r['pre3keep']['full'];pre.append([ds,do,dd,ds*hs.sum()/32,do*hs.sum()/32,dd*hs.sum()/32])
 ls=np.asarray(ls);beta=np.asarray(beta);pre=np.asarray(pre)
 return dict(held_K_logloss_by_half=dict(zip(['score','score_and_original','score_and_original_and_target'],ls.mean(0).tolist())),mean_abs_logodds_due_to_original_then_target=np.abs(beta).mean(0).tolist(),counts=dict(counts),three_vs_two_unequal_cost=dict(changed=[int(x) for x in (pre[:,:3]!=0).sum(0)],utility_delta=pre[:,3:].mean(0).tolist(),order=['new','ordinary','old_process']))
def summary(rr):
 ties=[r for r in rr if r['tie']]
 return dict(n=len(rr),policy=comparison(rr),bridge=belief(ties),witness_split=witness_split(ties))
def main():
 o=P/'blind1';au=read(o/'audit.json');rows=[]
 for i in range(8):
  f=o/f'verified_{i}.json.gz';assert hashlib.sha256(f.read_bytes()).hexdigest()==au['workers'][i]['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:rows+=json.load(g)
 primary=[r for r in rows if r['stratum']==1];secondary=[r for r in rows if r['stratum']==2];main=[r for r in primary if r['tie']];ss=[r for r in secondary if r['tie']]
 assert len(rows)==au['counts']['secondary']+au['counts']['primary'] and len(main)+len(ss)==au['counts']['third']
 results=dict(fit=read(P/'fit'/'model.json'),scope_notes={'fields':['net','new_protected_goal','loss_of_preserved_reference','timeliness','integrity'],'future_halves':'two separate 16-disturbance measurements per eligible case; not treated as seeds'},primary_ties=summary(main),secondary_ties=summary(ss),all_disputes=dict(n=len(primary),policy=comparison(primary)),disputes_non_ties=dict(n=len(primary)-len(main),policy=comparison([r for r in primary if not r['tie']])),secondary_all=dict(n=len(secondary),policy=comparison(secondary)),native=read(o/'exit.json')['wall'],audit=au)
 write(P/'result.json',results)
 # Deterministic report case order. Selection for exposition never changes reported groups.
 first=lambda seq:next(iter(seq),None);ke=lambda r:r['decision']['keep'];bf=lambda r:r['decision']['bridge']
 cs={ 'first_named_changed_action':first(r for r in main if bf(r)['winner'] is not None and ke(r)['full']!=ke(r)['old_process']), 'first_named':first(r for r in main if bf(r)['winner'] is not None),'first_named_wrong_or_unresolved':first(r for r in main if bf(r)['winner'] is not None and np.any(np.where(np.asarray(r['actual_sums'])[:,0]>0,0,np.where(np.asarray(r['actual_sums'])[:,0]<0,1,2))!=bf(r)['winner'])),'first_process_named_consequence_unresolved':first(r for r in main if r['H'] is not None and bf(r)['winner'] is None),'first_equal_score_different_bits':first(r for r in main if r['decision']['net']==0 and (r['decision']['receipt']%16//4 !=r['decision']['receipt']%4))}
 write(P/'examples.json',cs);print(len(rows),len(main),results['primary_ties']['bridge']['actual_named'],flush=True)
if __name__=='__main__':main()
