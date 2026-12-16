"""Post-gate decomposition of existing development records; no new tapes, roots or training."""
from audit470 import read,repair,label,gatepred
from collections import Counter
import json
def describe(i,tag):
 c=Counter();d=Counter();g=read(tag+'_gate.json')[0]
 for x in read(f'dev{i}.json'):
  for k,p in enumerate(x['f']['pairs']):
   if not repair(*p):continue
   for z in x['chains'][k]['full']:
    if z is None:continue
    o,l,u,b=z;c['active_tests']+=1;c['first_fact_reproduced']+=repair(o,l);c['early_and_reproduced']+=bool(repair(o,l) and 0<=b['routehit']<o['when'][0] and 0<=u['routehit']<o['when'][0]);c['combined_survivals']+=b['y'][2]
    if b['y'][2]:
     c['survive_control_only']+=o['y'][2] and not l['y'][2];c['survive_first_only']+=l['y'][2] and not o['y'][2];c['survive_both_controls']+=l['y'][2] and o['y'][2];c['survive_and_repair_reproduced']+=repair(o,l)
 for x in read(tag+'_gatecheck.json'):
  v=x['arms'][0];n,a,b=[sum(f for s,f in L) for L in v['ledger']];f=gatepred(g,v['x1'])>0;s=v['can2'] and gatepred(g,v['x2'])>0;u=b if s else a
  d['excess_failures_first_gate_vs_buy_with_gated_continuation']+=(n-u) if not f else 0;d['excess_failures_second_gate_given_first_bought_vs_always_buy']=d.get('excess_failures_second_gate_given_first_bought_vs_always_buy',0)+u-b
 return dict(assay=dict(c),voi_decomposition=dict(d))
if __name__=='__main__':print(json.dumps([describe(0,'warm'),describe(1,'short1')],indent=2))

