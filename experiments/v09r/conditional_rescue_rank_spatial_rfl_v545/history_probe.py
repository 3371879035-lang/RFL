from stage545 import *
from audit545 import loss,ci
import space545 as sp
def init_probe(src):
 global nets,cfg
 src=Path(src)
 nets=[weights(src/f'{j}r2.npz') for j in range(3)]
 cfg=rd(src/'calibration.json')['r']
def replay(row):
 c=W.context(row['r']);o=W.incumbent(c)
 sp.NO_GATE=False
 M,old,tr,_=block(c,0,o,[],0,'r',(nets,cfg))
 assert tuple(row['old'])==old and loss(tr)==loss(row['warm'])
 out=[]
 for mode in range(4):
  sp.NO_GATE=bool(mode&1)
  conf=cfg if mode<2 else dict(cfg,winner={k:'raw' for k in cfg['winner']})
  v=[]
  for keep in ('keep','clear'):
   h=M;t=[]
   for b in range(1,6):
    h,q,tr,_=block(c,b*10000,old,h if keep=='keep' else [],b,'r',(nets,conf))
    if not mode:
     q0,t0=row[keep][b-1]
     assert tuple(q0)==q and [u[:3] for u in t0]==json.loads(json.dumps([u[:3] for u in tr]))
    t.append(loss(tr))
   v.append(t)
  out.append(v)
 return out
if __name__=='__main__':
 src=sys.argv[1]
 name=sys.argv[2]
 with Pool(11,initializer=init_probe,initargs=(src,)) as p:
  v=np.array(list(p.map(replay,readlog(Path(src)/'commit1.gz'),chunksize=2)))
 np.save(name+'.npy',v)
 res={}
 for k,key in enumerate(['locked','no_gate','raw','raw_no_gate']):
  diff=v[:,k,1]-v[:,k,0];d=diff.sum(1)
  res[key]=dict(counts=v[:,k].sum((0,2)).tolist(),blocks=diff.sum(0).tolist(),effect=ci(d),vs_locked=ci(d-(v[:,0,1]-v[:,0,0]).sum(1)))
 put(name+'.json',res);print(res)
