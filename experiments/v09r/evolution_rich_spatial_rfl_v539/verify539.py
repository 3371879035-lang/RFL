"""Entry point for independent audit539.py, with namespaced auxiliary D and stream divergence."""
import audit539 as original
from audit539 import *
raw_gz=original.gz
raw_stats=original.stats
def gz(p):
 p=Path(p)
 if p.name!='grade2.gz':
  yield from raw_gz(p)
  return
 d=p.parent
 for file in ('collision.json','repair.json'):
  assert all(sha(d/k)==v for k,v in read(d/file).items())
 for row,fix in zip(raw_gz(p),raw_gz(d/'divergence.gz'),strict=True):
  assert row['root']==fix['root']
  row['carry_D']=row['D'];row['D']=fix['divergence']
  assert np.shape(row['D'])==(8,16) and np.isin(row['D'],[0,1]).all()
  yield row
def stats(row,marks,a):
 if a=='D':marks={**marks,'D':marks['carry_D']}
 return raw_stats(row,marks,a)
original.stats=stats
original.gz=gz
if __name__=='__main__':
 res=original.verdict()
 if Path('RESULTS.json').exists():assert res==read('RESULTS.json')
 else:
  with open('RESULTS.json','x') as f:json.dump(res,f,indent=2,allow_nan=False)
 if Path('SHA256SUMS.txt').exists():
  rows=Path('SHA256SUMS.txt').read_text().splitlines()
  for line in rows:
   h,k=line.split('  ',1);assert sha(k)==h
  assert set(line.split('  ',1)[1] for line in rows)=={p.as_posix() for p in Path('.').rglob('*') if p.is_file() and p.as_posix()!='SHA256SUMS.txt'}
 print('VERIFIED',res['status'],sha('RESULTS.json'))
