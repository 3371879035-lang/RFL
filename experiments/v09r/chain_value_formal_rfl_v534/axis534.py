"""Read archived matrices: row = strong, col = RFL. All benefits in axis534.json are positive in RFL's favour."""
import json,numpy as np
from pathlib import Path
from explain534 import raw,paired
report=json.loads(Path('RESULTS.json').read_bytes())
out={}
for k in ('B','stream'):
 if ('B' if k=='B' else 'C') not in report:continue
 row=report['B'] if k=='B' else report['C']['stream']
 data=raw('dev/'+k+'.grade')
 plans=raw('dev/'+k+'.plan');y=[];z=[]
 for g,t in zip(plans,data,strict=True):
  e=np.array([b['log'][0][1]['bit'] for b in g[0]['blocks']])
  mask=np.array([b<3 and b in e[:j] for j,b in enumerate(e)])
  def vals(q):
   return np.array([(q==3).sum(),-(q==0).sum(),-((q&1)==0).sum(),-((q&2)==0).sum()])
  a,b=t[0][:2]
  y.append([vals(a)-vals(b),vals(a[mask])-vals(b[mask])])
  z.append([int(((b[e==j]==j)&mask[e==j,None]).sum())-int(((a[e==j]==j)&mask[e==j,None]).sum()) for j in range(3)])
 w=np.array(z).sum(0);assert w.sum()==row['arms']['strong']['rec']-row['arms']['rfl']['rec']
 assert np.array(y)[:,0,0].sum()==row['arms']['rfl']['win']-row['arms']['strong']['win']
 info=json.loads(Path('exploratory534.json').read_bytes())[k]
 assert np.array_equal(w,info['code_delta'])
 out[k]={'rec_reduction':w.tolist()}
 for name,ar in zip(['all','repeat'],np.array(y).transpose(1,2,0)):
  out[k][name]={}
  for label,u in zip(['dual','double_loss','late','damage'],ar):
   assert u.sum()==-info[name][label]['total']
   out[k][name][label]=paired(u)
 print(k,w,[(j,v['total']) for j,v in out[k]['repeat'].items()])
Path('axis534.json').open('x').write(json.dumps(out,indent=1))
