"""Post-hoc only, archived rankings and outcomes. No fitting, new tapes or policy evaluation."""
from audit516 import *
def load_panel(p,tag):
 plan=p/(tag+'.transfer' if tag=='T' else tag+'.plan')
 return raw(plan),raw(p/(tag+'.grade'))
def margins(plan,grade,k):
 rows=[]
 for m,(y,_) in zip(plan,grade,strict=True):
  if k not in m['pred']:continue
  ids=m['f'];pr=m['pred'];f=pr['Full'][:,2]
  a=ids[int(f[ids].argmax())];b=ids[int(pr[k][ids,2].argmax())]
  if a==b:continue
  dy=y[:,a,2].astype(float)-y[:,b,2]
  rows.append(dict(r=m['r'],receipt=m['receipt']['Full']['bit'],gap=24*(f[a]-f[b]),net=int(sum(dy)),
                 rescue=int(sum(dy>0)),harm=int(sum(dy<0)),half=[int(sum(t)) for t in np.split(dy,2)]))
 def stats(rows):
  if not rows:return dict(n=0)
  return dict(n=len(rows),**{k:sum(d[k] for d in rows) for k in ['gap','net','rescue','harm']},
    half=np.sum([d['half'] for d in rows],0),paired=ci([d['net']/24 for d in rows]) if len(rows)>1 else None)
 rows.sort(key=lambda x:(x['gap'],x['r']))
 return dict(all=stats(rows),receipt={str(i):stats([d for d in rows if d['receipt']==i]) for i in range(4)},
           quartiles=[stats(list(part)) for part in np.array_split(np.array(rows,dtype=object),4)],rows=rows)
out={}
for p,tag in [(Path('.'),'T'),(Path('../end2end_chained_rfl_v515'),'T'),(Path('../end2end_chained_rfl_v515'),'A')]:
 name=('516' if p==Path('.') else '515')+tag
 h,g=load_panel(p,tag)
 out[name]={k:margins(h,g,k) for k in ['Pre','Summary','Internal','Mismatch']}
 for key,v in out[name].items():print(name,key,[(d['n'],round(d['gap'],2),d['net']) for d in v['quartiles']])
save('margins.json',out)
