"""Post-blind accounting, not a learner, not a new run. Partition the realized shortfall from ordinary practice."""
from pathlib import Path
import json,gzip
from functools import lru_cache
from collections import Counter
P=Path(__file__).resolve().parent;DU=[-2,-1,0,0,0,0,1,2]
@lru_cache(1)
def records(i,w,k):
 return json.loads((P/'blind1'/'capture'/str(i)/f'window_{w}_{k}'/'records.json').read_text(encoding='utf8'))['rows']
def run():
 def calc(rows):
  def partition(rows,func):
   o={}
   for r in rows:
    k=func(r);a=o.setdefault(k,Counter());a['n']+=1;a['changed']+=r['d']!=0;a['model_better']+=r['gap']>0;a['model_worse']+=r['gap']<0;a['changed_tie']+=r['d']!=0 and r['gap']==0;a['sum_gap_in_32_draw_units']+=r['gap'];a['future_better']+=r['future']>0;a['future_worse']+=r['future']<0;a['future_tie']+=r['future']==0
   return o
  changed=[r for r in rows if r['d']];out=dict(n=len(rows),nchanged=len(changed),gap=sum(r['gap'] for r in rows)/(len(rows)*32),neutral_and_trigger=partition(rows,lambda r:('both_zero_' if r['both_zero'] else 'nonzero_')+r['fire']),changed_by_votes=partition(changed,lambda r:r['votes']),changed_by_prior_and_ties=partition(changed,lambda r:('both_zero' if r['both_zero'] else 'nonzero')+('_mpositive' if r['m']>0 else '_nonpositive')),changed_by_ordinary_pre=partition(changed,lambda r:('both_zero:' if r['both_zero'] else 'nonzero:')+('old_negative' if r['pre']<0 else ('old_positive' if r['pre']>0 else 'old_tie'))));return out
 rows=[]
 for i in range(8):
  with gzip.open(P/'blind1'/f'cases_{i}.json.gz','rt',encoding='utf8') as g:S=json.load(g)
  for r in S:
   if r['stratum']!=1:continue
   rr=records(i,r['w'],r['k'])[r['u']];g=next(iter(rr['t7']['ids'][2]));f6=bool(rr['t6']['fire'][g]);f7=bool(rr['t7']['fire'][g]);v6=DU[r['v6'][0]];v7=DU[r['v7']];d=r['keep']['repeat']-r['keep']['ordinary_repeat'];y=sum(r['halves']);s=r['value']['ordinary_repeat'];pre=s-v6-v7
   if v6==v7==0:assert (r['m']>0)==bool(r['keep']['repeat']) and (pre>0)==bool(r['keep']['ordinary_repeat'])
   rows.append(dict(d=d,gap=d*y,future=y,both_zero=v6==v7==0,fire='twice' if f6 and f7 else ('once' if f6 or f7 else 'never'),pre=pre,m=r['m'],votes='model_only' if d>0 else ('ordinary_only' if d<0 else 'agree')))
 out=calc(rows);audit=json.loads((P/'blind1'/'audit.json').read_text(encoding='utf8'))['primary']['controls'];expect=audit['ordinary_repeat']['difference']-audit['repeat']['difference'];assert abs(out['gap']-expect)<1e-14
 (P/'failure_map.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':run()
