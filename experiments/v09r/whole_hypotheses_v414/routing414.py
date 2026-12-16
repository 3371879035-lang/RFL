"""Diagnostic after primary result. Separate the receipt deciding the next experiment from the empirical rule for keeping it."""
from common414 import *
from actor414 import plan,Actor,observe,DU
from infra410 import traces
def calc(out):
 rows={};groups={};prednet=0.;true=0.;maxerr=0.;nu=0;bad=Counter()
 for i in read(out/'start.json')['ids']:
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   for k in 'UT':
    for r in read(dp/(k+'_cases.json')):
     if 'q' not in r:continue
     aa,b,fix=r['A']['whole'],r['B']['whole'],r['B']['committed'];ka,ko=r['lock']['whole'],r['lock']['committed']
     if b==fix:continue
     key=('planned_repeat_to_alternative' if fix==aa else 'planned_alternative_to_repeat' if b==aa else 'alternative_to_another');obs=r['second']['y'][str(aa)]
     val=lambda j:sum(t['y'][str(j)][1] for t in r['held'])/8 if j>=0 else 0.;gain=val(ka)-val(ko)
     base=rows.setdefault(key,Counter());base.update(n=1,better=gain>0,worse=gain<0,gain=gain,final_changed=ka!=ko)
     z=groups.setdefault('neutral-local' if obs==[3,0,0] else 'neutral-no-visible-change' if obs[1:]==[0,0] else 'terminal-change',Counter());z.update(n=1,better=gain>0,worse=gain<0,gain=gain)
     if r['third']['y'][str(b)][1:]==r['third']['y'][str(fix)][1:]==[0,0]:bad.update(two_neutral=1,either_positive=bool(max(val(b),val(fix))>0),either_negative=bool(min(val(b),val(fix))<0))
     true+=gain;nu+=1
 dump(out/'routing.json',dict(changed=nu,change_type=rows,second_receipt=groups,whole_minus_committed_sum=true,neutral_third_checks=bad))
if __name__=='__main__':calc(H/sys.argv[1])

