"""Post-action diagnostic only; no model code, no new simulation. See OPPORTUNITY.md."""
from collections import Counter,defaultdict
from pathlib import Path
import json,gzip,sys
from statistics import fmean
P=Path(__file__).resolve().parent
def rows(f):
 with gzip.open(f,'rt',encoding='utf8') as s:
  for line in s:
   r=json.loads(line)
   if r['ph']=='blind':yield r
def wlt(ds):return [sum(d>0 for d in ds),sum(d<0 for d in ds),sum(d==0 for d in ds)]
def one(r):
 q=r['gr']['feedback'];a=r['cf']['picks'];h=r['future'];assert len(h)==4 and q['offer'] and not q['initial'][2]
 u=[fmean(t[j][0] for t in h) for j in range(3)]
 g=[fmean(t[j][1] for t in h) for j in range(3)]
 cp,fr=a['rich'],a['fresh'];ix=cp if q['paired'] else fr;assert ix==q['pick']
 gain=u[cp]-u[fr];path=r['paths'][cp][fr];assert path or not gain
 route=('identical_choice' if cp==fr else 'different_choice_same_path' if path==0 else 'changed_path_equal_utility' if not gain else 'higher_utility_route_chosen' if (gain>0)==q['paired'] else 'lower_utility_route_chosen')
 return dict(source=r['i'],track=r['k'],root=r['rt'],first=q['first'],chosen=ix,paid=q['paired'],paid_pick=cp,fresh_pick=fr,pilot_u=r['cf']['probe'],pilot_rule_agrees=r['cf']['local'],pilot_trigger=r['cf']['trigger'],pilot_changed=r['cf']['changed'],u=u,g=g,goals_ceiling=max(g),shockwise_menu_cover=fmean(max(v[1] for v in t) for t in h),shockwise_edit_effect=[t[2][0]-t[1][0] for t in h],utility_ceiling=max(u),route=route,path_fraction=path,held_edit_changed=r['physical'][0],held_edit_triggered=r['physical'][1],predicted_adv=q['adv'],route_delta=gain)
def summary(R):
 if not R:return None
 head=fmean(r['goals_ceiling'] for r in R);ach=fmean(r['g'][r['chosen']] for r in R);gaps=[r['goals_ceiling']-r['g'][r['chosen']] for r in R];assert abs(1-ach-(1-head)-fmean(gaps))<1e-9
 p=lambda r:r['u'][1]-r['u'][0];e=lambda r:r['u'][2]-r['u'][1]
 gap=fmean(r['utility_ceiling']-r['u'][r['chosen']] for r in R);alloc=fmean(max(r['u'][r['paid_pick']],r['u'][r['fresh_pick']])-r['u'][r['chosen']] for r in R)
 M=fmean(r['shockwise_menu_cover'] for r in R);sign=lambda v:(v>0)-(v<0);signs=[{sign(x) for x in r['shockwise_edit_effect']} for r in R];assert M+1e-12>=head and abs(1-ach-((1-M)+(M-head)+fmean(gaps)))<1e-9
 return dict(n=len(R),outcome_goal_achieved=ach,max_observed_fixed_program_goal=head,unmet_within_menu=1-head,missed_choice_goal=fmean(gaps),total_goal_shortfall=1-ach,all_three_fail_shock_fraction=1-M,shockwise_menu_cover=M,changing_whole_accounts_for=M-head,edit_effect_varied_in_sign_or_zero=sum(len(z)>1 for z in signs),edit_help_and_harm_same_root=sum({-1,1}<=z for z in signs),
  all_three_no_success=sum(not r['goals_ceiling'] for r in R),at_least_one_program_achieves=sum(r['goals_ceiling']>0 for r in R),choice_missed_roots=sum(d>0 for d in gaps),
  ceiling_above_default=sum(r['goals_ceiling']>r['g'][0] for r in R),best_attained_when_above_default=sum(r['goals_ceiling']>r['g'][0] and not d for r,d in zip(R,gaps)),
  route=Counter(r['route'] for r in R),posthoc_allocation_gap_u=alloc,posthoc_choice_gap_u=gap,remaining_after_best_of_two_readers=gap-alloc,
  parent_vs_base_utility=wlt([p(r) for r in R]),edit_vs_parent_utility=wlt([e(r) for r in R]),edit_vs_base_utility=wlt([r['u'][2]-r['u'][0] for r in R]),
  held_edit_never_physically_changed=sum(not r['held_edit_changed'] for r in R),held_edit_changed_but_same_u=sum(r['held_edit_changed']>0 and e(r)==0 for r in R),
  pilot_says_positive_but_held_not_positive=sum(r['pilot_u'][2]>r['pilot_u'][1] and e(r)<=0 for r in R),
  pilot_says_positive_edit_n=sum(r['pilot_u'][2]>r['pilot_u'][1] for r in R))
def main():
 raw=P/sys.argv[1];out=P/sys.argv[2];out.mkdir()
 R=sorted((one(r) for r in rows(raw/'roots.jsonl.gz') if r['cf']),key=lambda r:(r['source'],r['track'],r['root']));S=sorted({r['source'] for r in R})
 src={i:summary([r for r in R if r['source']==i]) for i in S}
 examples={v:next((r for r in R if r['route']==v),None) for v in ('higher_utility_route_chosen','lower_utility_route_chosen')}
 D=dict(all=summary(R),sources=src,source_equal={k:fmean(a[k] for a in src.values()) for k in ['outcome_goal_achieved','max_observed_fixed_program_goal','unmet_within_menu','missed_choice_goal','posthoc_allocation_gap_u','posthoc_choice_gap_u']},examples=examples)
 (out/'result.json').write_text(json.dumps(D,allow_nan=False,indent=2),encoding='utf8');print(len(R),D['all']['route'])
if __name__=='__main__':main()

