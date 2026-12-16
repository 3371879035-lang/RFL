"""Descriptive splits after STOP_X. Does not rerun any prediction."""
from audit513 import *
d=read('diagnosis.json')
x,y=[{r['r']:r for r in d[k]['rows']} for k in ('fixed','auto')]
J=[r for r in sorted(x.keys()&y.keys()) if x[r]['first']!=y[r]['first']]
out={'changed':{},'menu':{}}
for k in ['A','rr','rs','sr','ss']:
 v=np.array([y[r][k]-x[r][k] for r in J])
 out['changed'][k]=[sum(x[r][k] for r in J),sum(y[r][k] for r in J),v.sum(),ci(v/32)]
data=raw('align/x.menu')
for idx in (1,2):
 Z=[row[idx]['cells'] for row in data if row[idx]]
 for a in 'rs':
  pairs=[(c['r'+a],c['s'+a]) for c in Z]
  same=[(u,v) for u,v in pairs if u['menu'][u['j']]==v['menu'][v['j']]]
  identical=[(u,v) for u,v in same if u['j']==v['j']]
  out['menu'][a+str(idx)]=[[len(K),np.mean([abs(u['delta']-v['delta']) for u,v in K]),sum(bool(u['pick'])!=bool(v['pick']) for u,v in K)] for K in [same,identical]]
out['breakdown']={}
for k in 'rs':
 for idx in (1,2):
  for b in 'rs':
   vals=dict(roots=0,accepted=0,nomination=0,raw=0,final=0,forecast=0.,rescue=0,harm=0)
   for e in data:
    p=e[idx]
    if p is None or p['r'] not in J:continue
    g=p['cells'][k+b]
    vals['roots']+=1
    if g['pick']:vals['accepted']+=1;vals['forecast']+=g['delta']*32
   out['breakdown'][str(idx)+k+b]=vals
for (e,grades) in zip(data,raw('align/x.menu.grade')):
 for idx in (1,2):
  p=e[idx]
  if p is None or p['r'] not in J:continue
  Q,T=grades[idx-1];Y=np.array([[q[0]==3 for q in t] for t in T])
  for k in ['rr','rs','sr','ss']:
   g=p['cells'][k];v=out['breakdown'][str(idx)+k]
   a=Y[:,0];c=Y[:,Q.index(g['menu'][g['j']])];n=int(c.sum()-a.sum())
   v['nomination']+=n;v['raw']+=int(g['raw_gain']>0)*n
   if g['pick']:
    v['final']+=n;v['rescue']+=int((~a&c).sum());v['harm']+=int((a&~c).sum())
print(out['breakdown'])
save('comparison.json',out)
