from train546 import *
import stage546 as stage, natural546 as nat,extra546 as ext
from audit546 import panel
import tempfile
if __name__=='__main__':
 with tempfile.TemporaryDirectory(dir='.') as f:
  out=Path(f);base=21940000000000000
  pack=[]
  for i in range(2):pack.extend(sample((f,0,0,i,'r',base))[2])
  batchfile(out/'0r0.data.npz',pack)
  from audit546 import verify_targets
  verify_targets(out)
  obj=fit((out,0,0,'r',base,'1000'));print(obj)
  w=weights(out/'0r0.npz')
  nat.models={k:[w] for k in ARMS}
  import use546 as U,audit546 as A
  U.models=nat.models
  ranks=[U.rank_data((base,i,'r')) for i in range(16)]
  A.rankcfg={'enabled':True,'model':U.e.fit(ranks,0)}
  nat.ranks={a:A.rankcfg for a in ARMS}
  stage.models={k:([w],None) for k in 'rsdmxc'}
  stage.coeff={'r':dict(invalid=[0.]*14,coef=None,flip=[0.]*26)};stage.heads={a:dict(selected='direct',alpha=.5) for a in ARMS}
  for k in ARMS:ext.cache[(f,0,1,k)]=[w]
  for i in range(12):
   x=ext.firstcase((f,0,1,base,i))
   if x['r']['cases']:
    q=ext.teach((f,0,1,'r',x['root'],x['r']['old'],x['r']['cases'][0]))
    print(q[1][:3]);break
  cal=[z for i in [*range(8),*range(1536,1548)] for z in nat.case((base,i,'r'))[2]]
  X,Y=map(np.array,zip(*cal))
  cfg=nat.estimates(X,Y,"r",True)[0]
  print(cfg['winner'],X.shape)
  cfg['rank']=A.rankcfg
  U.config={'r':cfg}
  r=np.vstack([U.memory_data((base,i,'r')) for i in range(20)])
  assert not np.any(r[r[:,2]==0,3:7])
  A.memcfg=cfg['memory']=U.estimate_memory(r)
  stage.coeff['r']=cfg
  for k in stage.models:stage.models[k]=([w],cfg)
  for j in range(3):
   row=json.loads(json.dumps(stage.propose((j,base,0))))
   y=stage.grade((j,row))
   if j==2:print(row.keys(),y.keys())
   print(panel(j,[(row,y)],1)['counts'].get('r_fail'))

