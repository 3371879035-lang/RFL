"""Descriptive funnel on the completed fresh evaluation only; no training or simulated rollouts."""
from pathlib import Path
from collections import Counter
import json,numpy as np
P=Path(__file__).resolve().parent;out=P/'test1';j=lambda f:json.loads(f.read_bytes())
def main():
 assert (out/'result.json').is_file();z=Counter();loss=Counter();ties=Counter()
 for i in j(out/'start.json')['sources']:
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   for k in 'UT':
    for r in j(dp/(k+'_cases.json')):
     if 'nom' not in r:continue
     Y=np.mean([[t['y'][str(a)][1] for a in range(6)] for t in r['future']],0);z['all']+=1
     a,b=r['nom']['cross'],r['nom']['self'];ka,kb=r['keep']['cross'],r['keep']['self'];v=lambda h:0 if h<0 else Y[h];u,w=v(ka),v(kb);sel=v(r['keep']['mixed'])
     if a!=b:
      z.update(disagree=1,unequal_raw_nomination=int(Y[a]!=Y[b]),unequal_final=int(u!=w))
      if u==w:
       if Y[a]==Y[b]:s='same_observed_future_mean_for_both_nominations'
       elif ka<0 and kb<0:s='unequal_future_means_neither_passed'
       else:s='unequal_future_means_one_zero_kept_other_not_kept'
       ties[s]+=1
     if Y.max()>0:
      if max(Y[a],Y[b])<=0:s='neither_nominated_an_observed_positive'
      elif max(u,w)<=0:s='positive_nominated_but_neither_retained_positive'
      elif sel<=0:s='one_branch_retained_positive_router_missed'
      else:s='selected_branch_retained_positive'
      loss[s]+=1
 assert sum(loss.values())==j(out/'result.json')['diagnosis']['positive_offer'] and sum(ties.values())==z['disagree']-z['unequal_final']
 result=dict(readout='post hoc on 8 held disturbances; fixed two feasible routes; not causal blame',counts=z,unequal_nom_but_tied_final=ties,partition_of_positive_opportunities=loss,new_episodes=0)
 with (P/'opportunity.json').open('x',encoding='utf8') as fp:json.dump(result,fp,indent=2)
 print(result)
if __name__=='__main__':main()

