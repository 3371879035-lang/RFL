"""Retrospective value of measuring other earlier requests; empirical oracle clearly separated.
Existing post-lock public action intervention paths only; never used to choose retained policies.
For completely independent readout, use chronologically first 2 measurements to select action
time, remaining 2 to evaluate. Four programmes on each new tape per tick, not free."""
import json,gzip,sys
from pathlib import Path
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent
def report(rows):
 out=Counter();sums=np.zeros(7);total=0;count=0;timeline=Counter()
 for r in rows:
  F=np.array(r['details'])[:,:,0];m=len(F)
  if m<=1:continue
  f=r['q']['factual'];u=F.mean(1);ff=F[:,:2].mean(1);gg=F[:,2:].mean(1);j=int(ff.argmax());d=float(gg[j]-gg[f]);dt=r['gain']['factual']-r['gain']['same_scalar']
  sums+=[u[f],u.max(),gg[f],gg[j],gg.mean(),ff[f],ff[j]]
  out['model_not_first']+=f!=0;out['model_below_empirical_max']+=u[f]<u.max();out['later_separated_by_probe']+=j!=0;out['more_using_probe']+=d>0;out['less_using_probe']+=d<0;out['tie_using_probe']+=d==0;out['terminal_win_vs_scalar']+=dt>0;out['terminal_loss_vs_scalar']+=dt<0
  if f!=j:timeline[f'{r["i"]}:{r["k"]}']+=1
  total+=m;count+=1
 return dict(roots=count,candidate_ticks=total,metrics=dict(zip(['learned_full','retrospective_upper','learned_last2','selected_with_first2_eval_last2','uniform_last2','learned_first2','selected_on_first2_in_sample'],(sums/count).tolist())),counts={k:int(v) for k,v in out.items()},
             added_conditional_actor_runs_over_testing_only_one_on_two_tapes=4*(total-count)*2)
def main():
 us=P/sys.argv[1];dst=P/sys.argv[2];data=[json.loads(x) for x in gzip.open(us/'cases.jsonl.gz','rt',encoding='utf8')];v={k:report(rs) for k,rs in [('all',data)]+[(str(i),[r for r in data if r['i']==i]) for i in sorted(set(r['i'] for r in data))] if any(len(r['ts'])>1 for r in rs)}
 v['scope']='post-lock counterfactual localization analysis, not an online advantage; multiple candidate roots only; no extra simulations; extra actor runs logical before shared-parent reuse, reference not included.'
 dst.mkdir();(dst/'result.json').write_text(json.dumps(v,indent=2),encoding='utf8');print(v['all'])
if __name__=='__main__':main()
