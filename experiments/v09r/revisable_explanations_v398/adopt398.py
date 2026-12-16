"""Do not misattribute gains of a selected incumbent to a new feedback module."""
from read398 import P,J,K,U,store
import numpy as np
from collections import defaultdict,Counter
def main():
 result={}
 for job in ['run1','program1']:
  summary=defaultdict(Counter);detail={};r=P/job;assert (r/'readout/all.json').exists()
  for i in range(8):
   root=r/str(i)
   ad=J(root/('choice_before_blind.json' if job=='run1' else 'whole_selection_before_blind.json'))
   detail[i]=dict(selected=ad);lib={} if job=='run1' else J(root/'tested_library_before_trial.json')
   if job=='run1':
    for k,id0 in ad.items():summary[k+'/selected_source'].update({id0.split('_practice_')[0].split('_trial_')[0]:1})
   else:
    for d in sorted(root.glob('*_blind')):
     mat=J(d/'after_receipt_issued_before_any_trial_end.json');ends=J(d/'held_grading.json')
     for k in K:
      z=dict(np.load(d/(k+'_original_early.npz')));ctx=ad[k];dd=ends[k]['rows']
      for h,(o,t) in enumerate(zip(dd,mat[k])):
       gg=str(t['g']);options=t['commands'];v0=U(o['B']['bit'],o['actual']['4']['bit'],int(z['g'][h]));yi=U(o['B']['bit'],o['actual'][str(options['selected'])]['bit'],int(z['g'][h]))-v0;dc=ctx.get(gg,{}).get('selected','natural');id0=dc if dc in ['natural','neural','old_r'] else next(row['role'] for row in lib[k][gg] if row['id']==dc)
       summary[k+'/'+id0].update(n=1,net=yi,help=int(yi>0),harm=int(yi<0))
  result[job]=dict(totals=summary,by_source=detail)
 store(P/'admission_attribution.json',result)
if __name__=='__main__':main()

