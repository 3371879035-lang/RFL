"""Post-stop: contrast observed conditional vs global BOOST replacement using sealed executions only."""
from audit518 import *
from collections import Counter
cases=raw('T.cover');grades=raw('T.endgrade')
rows=[]
for h,g in zip(cases,grades,strict=True):
 if not g:continue
 r,d=[h['chains'][k] for k in 'rd']
 a,b=r['a'],d['a']
 if not (b[0][0]==3 and b[0][2:]==(-100,100,2) and a[0][0]==3 and a[0][-1]==2 and a[0][2:4]!=(-100,100)):continue
 records=[]
 for t,q in g:
  R,D=q[a],q[b];diff=next((i for i,(x,y) in enumerate(zip(R['executed'],D['executed'])) if x!=y),None)
  if diff is not None:
   assert R['executed'][diff]==3 and D['executed'][diff]==2
   assert R['state'][diff]==D['state'][diff]
  records.append(dict(tape=t,first=diff,x=None if diff is None else R['state'][diff],bits=[R['bit'],D['bit']],final=[q[k['final']]['bit'] for k in (r,d)]))
 rows.append(dict(root=h['r'],a=a,b=b,records=records))
def table(S):
 data=[z for x in S for z in x['records']]
 losses=[z for z in data if z['bits'][0]!=3 and z['bits'][1]==3]
 sums=lambda key:np.sum(np.array([z[key] for z in data])==3,0)
 return dict(n=len(S),first=sums('bits'),final=sums('final'),different=sum(z['first']!=None for z in data),
    down=dict(Counter(str(z['bits'][0]) for z in losses)),up=dict(Counter(str(z['bits'][1]) for z in data if z['bits'][0]==3 and z['bits'][1]!=3)),
    loss_state_work=dict(Counter(str(z['x'][3]) for z in losses)))
x=dict(all=table(rows),work=table([z for z in rows if z['a'][0][1]==3]))
print(x)
save('footprint.json',dict(exploratory=True,table=x,details=rows))
