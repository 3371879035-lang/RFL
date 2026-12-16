"""Recover lost action-divergence metadata, not a new statistical evaluation."""
from stage539 import *
from audit539 import gz,sha,read
def recover(z):
 row,grade=z;r=row['root'];assert grade['root']==r
 bits=[]
 for b,s in enumerate(row['shifts']):
  code=[]
  for j in range(16):
   vs={k:W.roll(W.context(r,0,s),1000000+b*100+j,tuple(row[k][b][0])) for k in 'rsD'}
   for k,v in vs.items():assert v['y'][2]==grade[k][b][j]
   code.append(int(vs['r']['actions']!=vs['s']['actions']))
  bits.append(code)
 return dict(root=r,divergence=bits)
if __name__=='__main__':
 d=Path(sys.argv[1]);assert d.name in ('dev','formal')
 assert all(sha(d/k)==v for k,v in read(d/'SEAL.json').items())
 inputs=['SEAL.json','OPEN.json','commit2.gz','grade2.gz']
 assert all(sha(d/k)==v for k,v in read(d/'collision.json').items())
 with Pool(11) as pool:
  writejob(pool,d/'divergence.gz',recover,zip(gz(d/'commit2.gz'),gz(d/'grade2.gz'),strict=True),sum(1 for _ in gz(d/'grade2.gz')))
 put(d/'repair.json',{k:sha(d/k) for k in inputs+['divergence.gz','collision.json']})
