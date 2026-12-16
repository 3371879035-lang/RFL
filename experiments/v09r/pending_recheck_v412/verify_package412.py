"""Test the unpacked implementation without the simulator or the research import paths."""
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import os,sys,json,hashlib,gzip
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from collections import Counter
def main():
 root=Path(__file__).resolve().parent;pkg=root/sys.argv[1];out=root/sys.argv[2];read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();count=Counter();roles=('full','v411','pre','recipient_only','unlinked','similar')
 with TemporaryDirectory(prefix='pending412-') as folder:
  with ZipFile(pkg) as z:z.extractall(folder)
  path=Path(folder);m=read(path/'weights_provenance.json');assert m['v412']==read(out/'start.json')['weights'] and all(sha(path/k)==v for k,v in m['files'].items())
  sys.path.insert(0,folder);from actor412 import Agent
  from memory412 import fingerprint
  for i in read(out/'start.json')['sources']:
   for k in 'UT':
    agents={n:Agent(folder,i,k,n) for n in roles}
    for dp in sorted((out/'capture'/str(i)).glob('*_blind'))[:2]:
     paths={}
     with gzip.open(dp/'native.jsonl.gz','rb') as f:
      for line in f:
       if b',"independent_visits",' in line:continue
       a=json.loads(line)
       if a[0]!=k:continue
       if a[2] in ('episode','edit'):paths[a[3]]=a[9 if a[2]=='episode' else 12]
     byid={r['rt']:r for r in read(dp/(k+'_cases.json')) if 'q' in r}
     def obs(r,t,j):
      j=str(j);yy=t['y'][j];return yy,fingerprint(paths[t['ids'][0]],paths[t['ids'][2][j]],r['opts'][int(j)],yy)
     for n,agent in agents.items():
      agent.start_panel();final={}
      for rt,r in byid.items():
       s=agent.start_failure(rt,paths[r['first'][0]],r['g'],r['opts']);assert s.q==r['q'];_,j=s.after_probe(*obs(r,r['first_test'],s.q));assert j==r['s'];rr,j=s.after_second(*obs(r,r['second_test'],j));ref=r['plan'].get('return_to',{}).get(n)
       if ref is None:assert (rr,j)==(rt,r['last'][n]);yy,fp=obs(r,r['third'],j)
       else:assert [rr,j]==ref;yy,fp=obs(byid[rr],r['returns'][str(rr)],j);count['real_origin_tickets']+=1
       act=s.after_ticket(yy,fp);assert act[rt]==r['initial'][n];final.update(act);count['sessions']+=1;count['decisions']+=4
      assert final=={rt:r['final'][n] for rt,r in byid.items()}
     count['sampled_roots']+=len(byid)
  assert all(Path(sys.modules[k].__file__).parent==path for k in ('actor412','actor411','memory412','decision411'))
 with (out/'package_audit.json').open('x') as f:json.dump(dict(zip=sha(pkg),counts=count,roles=roles,subset='first two full panels per source and track',new_simulations=0),f)
 print(count)
if __name__=='__main__':main()
