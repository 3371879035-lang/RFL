"""Post-stop; fixed candidate set and previously frozen forecasts only."""
from audit546 import *
from collections import defaultdict
groups=defaultdict(list);ledger=[]
for a,b in zip(gz('dev/commit1.gz'),gz('dev/grade1.gz')):
 if not all(sum(x)>=4 and sum(z)<=2 for x,z in b['evidence']):continue
 P=np.array(a['changed_base_rates']);ref=P[0,0];d,c,u=np.array(a['changed'][4]).T
 scores=dict(conditional=(1-ref)*P[:,1]-ref*P[:,2],legacy=d*c*(2*u-1),direct=P[:,0]-ref,
  rescue=P[:,1],break_only=-P[:,2])
 # Oracle decomposition using only disjoint screen tapes, not a deployable method.
 oracle=np.mean([v for g in b['evidence'] for v in g[1]])
 scores['screen_base']=(1-oracle)*P[:,1]-oracle*P[:,2]
 scores['screen_rescue']=np.array([np.mean(np.array(o['screen'])*(1-np.array(b['options'][0]['screen']))) for o in b['options']])
 G=np.array([sum(o['confirm']) for o in b['options']]);D=np.array([sum(o['discover']) for o in b['options']])
 rec=dict(root=a['r'],hold=0,discovery=int(G[D.argmax()]-G[0]),final=int(G[a['changed'][2].index(a['changed'][0])]-G[0]),old=int(G[0]),expected_old=16*ref)
 for k,v in scores.items():
  j=1+np.argmax(v[1:]) if len(v)>1 else 0
  if k=='conditional':assert j==a['changed_nom']
  rec[k]=int(G[j]-G[0])
  rec[k+'_positive']=rec[k]*int(v[j]>0)
  rec[k+'_forecast']=float(v[j])*16
  rec[k+'_zero']=int(G[j]==0)
 rec['direct_delta']=rec['direct']-rec['conditional']
 rec['screen_base_delta']=rec['screen_base']-rec['conditional']
 rec['legacy_delta']=rec['legacy']-rec['conditional']
 prior=a['changed_invalid'][1]
 for key in (['all','prior','seen' if a['r']%2 else 'unseen'] if prior else ['all','no_prior']):groups[key].append(rec)
 ledger.append(rec)
out={k:{field:ci([r[field] for r in rows]) for field in rows[0] if field!='root'} for k,rows in groups.items()}
for k,stats in out.items():print(k,{f:round(stats[f]['total'],1) for f in ('old','expected_old','discovery','conditional','legacy','direct','rescue','break_only','final','conditional_forecast','screen_base','screen_rescue')})
with open('rank_probe.json','x') as f:json.dump(dict(groups=out,ledger=ledger),f,indent=1)

