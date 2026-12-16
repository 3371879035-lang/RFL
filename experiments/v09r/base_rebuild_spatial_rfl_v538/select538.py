from audit538 import *
from collections import defaultdict
def analyze():
 D=Path('pilot')
 cells=['11','01','10','00']
 assert all(sha(p)==h for name in ('lock','seal') for p,h in read(D/(name+'.json')).items())
 groups=defaultdict(lambda:defaultdict(list))
 def add(k,x):
  for key in keys:groups[key][k].append(float(x))
 def triple(name,menu,k):
  y,d=menu[k];a=menu[0][0]
  add(name+'D',sum(d));add(name+'save',sum(t>z for t,z in zip(y,a)));add(name+'harm',sum(t<z for t,z in zip(y,a)))
 for i,(row,disc,v,c) in enumerate(zip(*(gz(D/(p+'.gz')) for p in ['entry','discovery','decide','confirm']),strict=True)):
  assert row['r']==disc['r']==v['r0']==c['r']==18700003000000000+i
  mm='familiar' if i%2 else 'held'
  ex=all(sum(a)>=4 and sum(b)<=2 for a,b in disc['evidence'])
  keys=['all',mm]+(['expired',mm+'_expired'] if ex else [])
  gain={};sav={}
  for j,n in enumerate(['local','base']):
   x=disc['score'][j];y=c['score'][j]
   a,b=[np.array([sum(t) for t,d in m]) for m in (x,y)]
   l=disc['pick'][j];assert l==a.argmax()
   u=a-a[0];w=b-b[0]
   add(n+'N',len(y));add(n+'new',sum(p[:4]!=row['old'][:4] for p in row['Q'][j]))
   add(n+'discovery',max(u));add(n+'confirm',w[l]);add(n+'oracle',max(w))
   add(n+'rescued',w[l]>0);add(n+'possible',max(w)>0);add(n+'both',any((w>0)&(u>0)))
   add(n+'moved',l>0);triple(n,y,l)
   for t in range(1,len(y)):triple(n+'all',y,t)
   if j:add('paired',w[l]-prev)
   prev=w[l]
   for k in cells:
    if int(k[1])!=j:continue
    for arm in 'rsd':
     t=k+arm;nom,pick,_=v[k][arm]
     add(t+'nom',w[nom]);add(t+'gain',w[pick]);add(t+'hit',w[nom]>0);add(t+'revised',pick!=0)
     add(t+'rescued',w[pick]>0);triple(t,y,pick);gain[t]=w[pick]
  for arm in 'rsd':
   a,b,c1,d=(gain[k+arm] for k in cells)
   add(arm+'_carry',(a-b+c1-d)/2);add(arm+'_base',(a-c1+b-d)/2);add(arm+'_interaction',a-b-c1+d);add(arm+'_11vs00',a-d)
 assert i==511
 tab={g:{k:ci(v) for k,v in z.items()} for g,z in groups.items()}
 score={k:[tab[g][k+'r'+z]['total'] for g,z in [('familiar_expired','gain'),('familiar_expired','nom'),('familiar','gain')]] for k in cells}
 return dict(choice=max(cells,key=score.get),score=score,groups=tab)
