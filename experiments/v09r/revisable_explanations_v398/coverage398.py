"""Locate a broken link using all actually tested branches, never credit an after-the-fact oracle as a policy."""
from read398 import P,J,U,target,store,K
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
def one(x):
 kind,i,R,C=x;S=defaultdict(Counter);by=defaultdict(Counter);ex={}
 def inc(k,ys,hacts,groups,cur,was,det=None):
  t=np.asarray(ys);best=np.max(t);any_change=bool(np.ptp(t)>0);offered=max(t[h] for h in hacts);v=t[cur];prior=t[was]
  for g in groups:
   S[k+'/'+g].update(n=1,possible=int(best>0),feasible_gain=int(best),different_outcomes=int(any_change),offered_gain=int(offered),offered_improvement=int(offered>0),returned_gain=int(v),returned_improvement=int(v>0),harm=int(v<0),cover_miss=int(best>0 and offered<=0),choice_miss=int(offered>0 and v<=0),coverage_regret=int(best-offered),choice_regret=int(offered-v),old_would_help=int(prior>0),old_would_harm=int(prior<0))
 root=R/str(i)
 for d in sorted(root.glob('*_practice')):
  if kind=='A':
   f=d/'third_measured_and_next_learning.json'
   if not f.is_file():continue
   pred=J(d/'third_predictions_and_issued_programs.json')['pred'];a=J(f)
   for k in K:
    for o,pp,receipt in zip(a[k]['actual'],pred[k],a[k]['feedback']):
     y=np.r_[0.,target(o)[:3]];names=['keep','base','source','geometry','pooled','swapped','usefulness','discovery','random','repeat_source','repeat_witness','nearest','old_neural'];acts=[np.argmax(np.r_[0,pp[n][:3]]) for n in names]
     gr=['all','orig_met' if o['c']&o['g'] else 'orig_miss','witness_refuted' if receipt['usefulness']['falsified'] else 'witness_compatible']
     inc(k,y,acts,gr,acts[names.index('usefulness')],acts[names.index('source')])
     by[k].update(n=1,late_actually_flipped=int(o['L']!=o['c'] or o['N']!=o['R']),early_actually_flipped=int(o['N']!=o['c'] or o['L']!=o['R']),any_terminal_change=int(len({o['c'],o['N'],o['L'],o['R']})>1))
  else:
   f=d/'complete_third_grading_and_label.json'
   if not f.is_file():continue
   a=J(f);nom=J(d/'third_actual_receipt_and_submissions.json');extra=J(d/'new_literal_before_purchase.json');src=J(d/'donor_actual_and_first_witness_program.json');wo=J(d/'observed_first_witness.json');won=J(d/'new_literal_outcomes.json')
   for k in K:
    q=dict(np.load(d/(k+'_original_early.npz')))
    for o,nn,qq,ds,ww,ans in zip(a[k],nom[k],extra[k],src[k],wo[k],won[k]):
     h=o['t'];g=int(q['g'][h]);B=o['B']['bit'];vals=o['actual'];cs=[vals[str(a)]['bit'] for a in range(5)];y=np.array([U(B,c,g)-U(B,cs[4],g) for c in cs]);den=nn['choices']
     inc(k,y,list(den.values()),['all','orig_met' if cs[4]&g else 'orig_miss'],den['value'],den['before'])
     by[k].update(n=1,any_terminal_change=int(len(set(cs))>1),nominated_nondefault=int(den['value']!=4),opportunity_ignoring_donor=int(y.max()>0 and y[ds['program']]<=0))
     if qq['indices']:
      b0=ww['B']['bit'];base=ww['actual']['4']['bit'];req=qq['indices']['value'];fact=U(b0,ans['value']['bit'],g)-U(b0,base,g);sy=ds['y'][req];ty=y[req]
      by[k].update(paid=1,changed_terminal=int(ans['value']['bit']!=base),on_site_positive=int(fact>0),on_site_negative=int(fact<0),diff_donor=int(sy!=fact),third_agrees_witness_not_donor=int(sy!=fact and ty==fact),third_agrees_donor_not_witness=int(sy!=fact and ty==sy),third_agrees_neither=int(sy!=fact and ty!=sy),witness_good_and_third_good=int(fact>0 and ty>0))
 return i,dict(S),dict(by)
def main():
 folder=P/'coverage';folder.mkdir()
 for n,r in [('A',P/'run1'),('B',P/'program1')]:
  assert (r/'readout/all.json').exists();nn=defaultdict(Counter);ev=defaultdict(Counter);out={}
  with ProcessPoolExecutor(max_workers=3) as pool:
   for i,a,b in pool.map(one,[(n,i,r,None) for i in range(8)]):
    out[i]=dict(coverage=a,physics=b)
    for k,t in a.items():nn[k].update(t)
    for k,t in b.items():ev[k].update(t)
  store(folder/(n+'.json'),dict(label='Post-hoc opportunity accounting, oracle is only a decomposition not an earned action',aggregate=nn,physics=ev,by_source=out))
if __name__=='__main__':main()

