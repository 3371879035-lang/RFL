"""Diagnostic: if we only fixed WHICH of the three actual witness questions to buy, how much could move? No oracle deployed."""
from read398 import P,J,K,U,store
from collections import Counter,defaultdict
import numpy as np
def main():
 r=P/'program1';assert (r/'readout/all.json').exists();rec=defaultdict(Counter);per={}
 for i in range(8):
  ss=defaultdict(Counter)
  for d in sorted((r/str(i)).glob('*_practice')):
   f=d/'complete_third_grading_and_label.json'
   if not f.exists():continue
   a=J(f);nm=J(d/'third_actual_receipt_and_submissions.json');pr=J(d/'frozen_programs_before_third_receipt.json');aq=J(d/'new_literal_before_purchase.json')
   for k in K:
    z=dict(np.load(d/(k+'_original_early.npz')));di=ss[k]
    for t,ro,q,gr in zip(nm[k],pr[k],aq[k],a[k]):
     h=t['t'];g=int(z['g'][h]);y=gr['actual'];B=gr['B']['bit'];v=np.array([U(B,y[str(n)]['bit'],g)-U(B,y['4']['bit'],g) for n in range(5)]);cmd=t['choices'];opt=[cmd[n] for n in ('value','ground','random')];phys=[y[str(n)]['id'] for n in opt];rq=q['indices'];ids=list(rq.values());vs=v[opt];poss=v.max()>0;best=vs.max();got=vs[0]
     di.update(n=1,asked_distinct_questions=int(len(set(ids))>1),programs_disagree_on_physical_action=int(len(set(phys))>1),question_changes_task_effect=int(np.ptp(vs)>0),physical_opportunities=int(poss),none_of_three_programs_exploits=int(poss and best<=0),at_least_one_exploits=int(poss and best>0),chosen_exploits=int(got>0),chosen_harm=int(got<0),best_question_would_avoid_harm=int(got<0 and best>=0),best_question_would_improve=int(best>got),expost_question_regret=int(best-got),expost_all_actions_regret=int(v.max()-got),distinct_late_effects=int(np.ptp(v)>0))
  per[i]=dict(ss)
  for k,a in ss.items():rec[k].update(a)
 store(P/'question_or_execution.json',dict(diagnostic='Post hoc same question slate, same three policies/same third; NOT the performance of an attainable learner nor of all possible questions.',metrics=rec,sources=per))
if __name__=='__main__':main()

