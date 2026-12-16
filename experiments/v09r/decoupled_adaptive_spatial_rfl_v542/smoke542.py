from train542 import *
import stage542 as stage, natural542 as nat,extra542 as ext
from audit542 import panel
import tempfile
if __name__=='__main__':
 with tempfile.TemporaryDirectory(dir='.') as f:
  out=Path(f);base=20400000000000000
  pack=[]
  for i in range(2):pack.extend(sample((f,0,0,i,'r',base))[2])
  batchfile(out/'0r0.data.npz',pack)
  obj=fit((out,0,0,'r',base));print(obj)
  w=weights(out/'0r0.npz')
  nat.models={k:[w] for k in ARMS}
  stage.models={k:([w],None) for k in 'rsdmxc'}
  stage.coeff={'r':dict(invalid=[0.]*14,coef=None,flip=[0.]*26)};stage.heads={a:dict(selected='direct') for a in ARMS}
  for k in ARMS:ext.cache[(f,0,1,k)]=[w]
  for i in range(12):
   x=ext.firstcase((f,0,1,base,i))
   if x['r']['cases']:
    q=ext.teach((f,0,1,'r',x['root'],x['r']['old'],x['r']['cases'][0]))
    print(q[1][:3]);break
  cal=[z for i in range(5) for z in nat.case((base,i,'r'))[2]]
  X,Y=map(np.array,zip(*cal))
  print(nat.estimates(X,Y)[0]['n'])
  for j in range(3):
   row=json.loads(json.dumps(stage.propose((j,base,0))))
   y=stage.grade((j,row))
   if j==2:print(row.keys(),y.keys())
   print(panel(j,[(row,y)],1)['counts'].get('r_fail'))
