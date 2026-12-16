"""Saved development candidates only. No new simulations; not part of gate."""
from audit495 import raw,save
from verifyC import classify,diverge
from collections import Counter
agg=Counter()
for p,y in zip(raw('chain.plan'),raw('chain.grade'),strict=True):
 a=p['receipt'];o=p['o'];Q=p['Q'];k=p['full'][0]
 agg['entry_'+str(o['bit'])]+=1
 agg['chosen_'+('A' if not k else 'O' if k==1 else 'AB' if len(Q[k])==2 else 'B')]+=1
 if o['bit']==0:agg['O0_A'+str(a['bit'])]+=1
 if not(o['bit']==0 and a['bit'] in (1,2) and diverge(o['executed'],a['executed'])):continue
 agg['AB_slots']+=sum(len(q)==2 for q in Q)
 for t in y:
  agg['tapes']+=1
  agg['any_AB_win']+=int(any(len(q)==2 and t[i][0]==3 for i,q in enumerate(Q)))
  if not(t[1][0]==0 and t[0][0] in (1,2) and diverge(t[1][1],t[0][1])):continue
  agg['local_replicate']+=1
  agg['replicated_any_AB']+=int(any(classify(t,Q,j)!='none' for j in range(len(Q))))
  agg['replicated_any_B']+=int(any(len(q)==1 and i!=0 and t[i][0]==3 for i,q in enumerate(Q)))
save('chain_diagnostic.json',dict(agg))
print(agg)