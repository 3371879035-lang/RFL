"""Post-lock description; reads real incurred receipts; no new policy, fit or trial."""
import json
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_text(encoding='utf8'))
if __name__=='__main__':
 d=P/'blind1'; a=rd(d/'audit_and_metrics.json'); sums=Counter();funnel=Counter();examples={};by={}
 for f in sorted((d/'capture').glob('*/*_blind/*_cases.json')):
  for r in rd(f):
   if 'q' not in r:continue
   A=r['A']['direct']; B=r['B']; K=r['lock']; risk={}
   def gain(k):return sum(t['y'][str(k)][1] for t in r['held'])/8 if k>=0 else 0.
   if B['fixed']==B['model']:continue
   uu=r['second']['y'][str(A)]; tag='复试本方案' if B['model']==A else '离开原定复试' if B['fixed']==A else '两个不同备选'; opt='跟随回执改选' if B['direct']==B['model'] else '沿用预案'
   v={j:gain(K[j]) for j in ('direct','model','fixed')}; z=v['model']-v['fixed']; key=f"{tag} / {opt}"; c=by.setdefault(key,Counter());c.update(n=1,model_better=z>0,plan_better=z<0,equal=z==0,direct_minus_plan=v['direct']-v['fixed'])
   funnel.update(choices_disagree=1,same_retained=K['model']==K['fixed'],same_original=K['model']==K['fixed']==-1,different_retained=K['model']!=K['fixed'],different_eight_outcome=z!=0,both_third_utility_neutral=r['third']['y'][str(B['model'])][1]==r['third']['y'][str(B['fixed'])][1]==0,at_least_one_third_improved=max(r['third']['y'][str(B[j])][1] for j in ('model','fixed'))>0)
   if z==0:continue
   picks='选对' if v['direct']==max(v['fixed'],v['model']) else '选错';sums[picks]+=1
   ix=opt+' / '+picks
   if ix in examples:continue
   cases=r['opts']; ps=[(i,) for i in range(len(cases))]+[tuple(sorted((i,j),key=lambda k:cases[k][0])) for i in range(len(cases)) for j in range(i+1,len(cases)) if cases[i][0]!=cases[j][0]]
   rule=lambda n:[cases[t] for t in ps[n]] if n>=0 else []
   examples[ix]={'case':f"{f.parent.parent.name}/{f.parent.name}/{f.name}/{r['h']}",'ordinary_seed':r['rt'],'A':rule(A),'actual_A_receipt':uu,'model_nomination':rule(B['model']),'plan_nomination':rule(B['fixed']),'model_third_receipt':r['third']['y'][str(B['model'])],'plan_third_receipt':r['third']['y'][str(B['fixed'])],'predicted_margin_before_and_after':r['pred'],'direct_kept':rule(K['direct']),'model_kept':rule(K['model']),'plan_kept':rule(K['fixed']),'mean_actual_gain_eight_after_lock':v}
 assert sum(c['n'] for c in by.values())==a['choice']['disagree'] and sums['选对']==a['choice']['picked_the_better']
 dest=P/'trace_evidence.json';dest.write_text(json.dumps({'funnel':funnel,'disagreement_cells':by,'informative':sums,'examples_first_in_sorted_capture':examples},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(sums)

