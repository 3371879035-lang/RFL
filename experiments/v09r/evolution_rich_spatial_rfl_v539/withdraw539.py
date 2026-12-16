"""Descriptive, paired first receipt analysis, not a new gate."""
from audit539 import *
from collections import Counter
z=Counter()
for a,b in zip(gz('dev/commit1.gz'),gz('dev/grade1.gz'),strict=True):
 if all(sum(x)>=4 and sum(y)<=2 for x,y in b['evidence']):
  z[(a['stable'][1][2][2],a['changed'][1][2][2],int(a['stable'][0]!=a['old']),int(a['changed'][0]!=a['old']))]+=1
print('stable_escape changed_escape stable_revoke changed_revoke n')
for k,v in sorted(z.items()):print(*k,v)
print('net by paired receipt')
for h in sorted(set(k[:2] for k in z)):
 print(*h,sum(n*(k[3]-k[2]) for k,n in z.items() if h==k[:2]))
