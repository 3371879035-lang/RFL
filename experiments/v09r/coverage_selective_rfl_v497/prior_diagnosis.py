"""Read-only historical diagnosis on v496 training rows, never fed back to v497."""
from core497 import *
old=Path('../selective_process_rfl_v496')
with np.load(old/'r.npz') as f:w=dict(f)
rows=[]
for h,proof in zip(raw(old/'P.plan'),raw(old/'P.grade')):
 if not proof:continue
 o=h['o'];s=State(0,[],None);s.observe((),o,False)
 Q=[(a,) for a in active(o)]
 score=head(w,history(s.M,0),s.query(Q,s.left))[:,11]
 order=np.argsort(-score,kind='stable');rank={Q[i][0]:j+1 for j,i in enumerate(order)}
 pos=set(i for ev in proof for i in ev['wins'])
 for ax in [1,2]:
  candidates=[(rank[a],int(i in pos)) for i,(a,v,_) in enumerate(h['repairs']) if v['bit']==ax]
  if candidates:
   rows.append(dict(axis=ax,n=len(candidates),hits=sum(j for i,j in candidates),first=min(i for i,j in candidates),root=h['r']))
report={}
for ax in (1,2):
 g=[r for r in rows if r['axis']==ax]
 report[ax]=dict(available=len(g),programs=sum(r['n'] for r in g),positive=sum(r['hits'] for r in g),top1=sum(r['first']==1 for r in g),top7=sum(r['first']<=7 for r in g),median_rank=np.median([r['first'] for r in g]))
print(report);put('prior_diagnosis.json',dict(report=report,rows=rows))
