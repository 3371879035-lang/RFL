"""Execute modules from an extracted actor distribution WITHOUT research-code imports."""
from pathlib import Path
import os,sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import json,gzip,hashlib
from collections import Counter
def read(p):return json.loads(p.read_bytes())
def main():
 root=Path(__file__).resolve().parent;pkg=root/sys.argv[1];out=root/sys.argv[2];res=out/'package_checked.json'
 with TemporaryDirectory(prefix='actor411-') as path:
  pp=Path(path)
  with ZipFile(pkg) as z:z.extractall(pp)
  prov=read(pp/'provenance.json');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
  assert all(sha(pp/k)==v for k,v in prov['files'].items()) and sha(pp/'freeze.npz')==read(out/'start.json')['frozen']
  sys.path.insert(0,path);from actor411 import Actor
  import numpy as np
  met=Counter();sources=read(out/'start.json')['sources'];roles=('full','plain','mask_second','advance','repeat','direct3','old_cross','yoked','simple_switch','analytic','information','history_fit','half_fit')
  for i in sources:
   for k in 'UT':
    ac=Actor(path,i,k);applied=0
    for d in sorted((out/'capture'/str(i)).glob('*_blind')):
     with gzip.open(d/'native.jsonl.gz','rb') as g:
      tr={}
      for line in g:
       if b',"ordinary","episode",' not in line:continue
       v=json.loads(line)
       if v[0]==k:tr[v[4]]=v[9]
     for r in read(d/(k+'_cases.json')):
      if 'q' not in r:continue
      ab=ac.after_failure(tr[r['h']],r['g'],r['opts'])
      for n in roles:
       ss=ab.start(n,r['perm']);q=ss.q;assert q==r['q'][n];s=ss.after_probe(r['first_test']['y'][str(q)]);assert s==r['s'][n]
       b=ss.after_incumbent(r['second_test']['y'][str(s)]);assert b==r['b'][n]
       if n=='full':assert ss.forecast==r['forecast']
       j=ss.after_challenge(r['third']['y'][str(b)]);assert j==r['keep'][n]
       if n=='full':np.testing.assert_allclose(ss.posterior,r['post'])
       met.update(sessions=1,decisions=4)
      applied+=1
      if applied>=4:break
     if applied>=4:break
    met.update(roots=applied)
  assert all(Path(sys.modules[k].__file__).parent==pp for k in ('actor411','agent409','decision411','commit411','policy411','learner407','inquiry409','history409','reader410'))
  with res.open('x',encoding='utf8') as f:json.dump(dict(zip=sha(pkg),roots_rule='first four eligible per source and track',counts=met,roles=roles,new_environment_calls=0),f)
  print(met)
if __name__=='__main__':main()
