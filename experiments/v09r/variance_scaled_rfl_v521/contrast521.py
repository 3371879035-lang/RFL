"""Post-stop descriptions only; no new trials, thresholds or gate selection."""
from audit521 import *
from power521 import calc
from collections import Counter
z=read('RESULTS.json')
v=read('V.audit')
out={}
for tag in 'TC':
 c=z[tag]['coverage' if tag=='T' else 'chain']
 tab=Counter()
 for h,proof in zip(raw(tag+'.cover'),raw(tag+'.cgrade'),strict=True):
  if not proof:continue
  m=h['terminal']
  if len(m['menu'][m['pick']])!=2:continue
  for row in proof:
   trials=row['decisions']['pick'];o,a,b,ab=[q['bit'] for q in trials]
   def diff(i,j):return any(u!=v for u,v in zip(trials[i]['executed'],trials[j]['executed']))
   if o!=0 or a not in (1,2) or ab!=3 or not diff(0,1):continue
   if b==3:elem='sufficient' if diff(2,3) else 'prevention'
   elif b in (1,2) and all(diff(i,j) for i,j in [(0,2),(1,3),(2,3)]):elem='strict'
   else:elem='conditional_non_strict'
   tab[elem]+=1
 assert tab['strict']==c['local']['tapes'][-1]
 out[tag]=dict(tape_classification=tab,repeat_halves=sum(any(t<717 for t in d['hit_ids']) and any(t>=717 for t in d['hit_ids']) for d in c['details']))
out['chain_s_no_correction']=calc(z['C']['chain']['end2end']['pair']['s']['per_root'],1536,1)
out['chain_by_arm']={}
for arm in 'rsd':
 values=[t['coverage']['end2end']['arms'][arm]['F'] for t in v['panels'].values()]
 out['chain_by_arm'][arm]=dict(scores=values,vs_mean=values[-1]-np.mean(values[:3]))
print(out)
save('contrasts.json',out)
