from read398 import P,J,store,U,K
from collections import Counter
import numpy as np
def main():
 old=J(P/'coverage/B.json');out=J(P/'coverage/B.json');summe={k:Counter() for k in K}
 for i in range(8):
  measured={k:Counter() for k in K}
  for d in (P/'program1'/str(i)).glob('*_practice'):
   if not (d/'complete_third_grading_and_label.json').exists():continue
   cases,don,ww,asked,answers=[J(d/(n+'.json')) for n in ['complete_third_grading_and_label','donor_actual_and_first_witness_program','observed_first_witness','new_literal_before_purchase','new_literal_outcomes']]
   for k in K:
    gs=np.load(d/(k+'_original_early.npz'))['g']
    for o,s,w,q,a in zip(cases[k],don[k],ww[k],asked[k],answers[k]):
     if not q['indices']:continue
     n=q['indices']['value'];g=int(gs[o['t']]);b=w['B']['bit'];v=U(b,a['value']['bit'],g)-U(b,w['actual']['4']['bit'],g);sy=s['y'][n];B=o['B']['bit'];ty=U(B,o['actual'][str(n)]['bit'],g)-U(B,o['actual']['4']['bit'],g)
     if sy==v:continue
     measured[k]['diff_donor']+=1;measured[k]['third_agrees_witness_not_donor' if ty==v else 'third_agrees_donor_not_witness' if ty==sy else 'third_agrees_neither']+=1
  for k in K:
   m=measured[k];p=out['by_source'][str(i)]['physics'][k];assert all(m[n]==p[n] for n in ['diff_donor','third_agrees_witness_not_donor','third_agrees_donor_not_witness']);assert m['diff_donor']==sum(m[n] for n in ['third_agrees_witness_not_donor','third_agrees_donor_not_witness','third_agrees_neither']);p['third_agrees_neither']=m['third_agrees_neither'];summe[k].update(m)
 for k in K:out['physics'][k]['third_agrees_neither']=summe[k]['third_agrees_neither']
 out['supersedes']='coverage/B.json: original neither counted witness agreement a second time. Only third_agrees_neither changed, by source and summed; no change to physical actions, costs, action coverage, primary native or readouts.'
 store(P/'coverage'/'B.corrected.json',out);print(summe)
if __name__=='__main__':main()

