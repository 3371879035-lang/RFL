from pathlib import Path
import sys
P=Path(__file__).resolve().parent;A=P.parent;sys.path.insert(0,str(A))
from fresh407b import prepare,sha,j,put,ProcessPoolExecutor,np,gzip,json
from precision407 import Model
import shutil,zipfile
def one(arg):
 i,out,run=arg;mem=prepare(i);ms={}
 for k in 'UT':
  shutil.copyfile(A/'feedback407'/f'{i}_{k}.npz',out/f'{i}_{k}.npz')
  with (out/f'{i}_{k}_inverse.npy').open('xb') as f:np.save(f,mem[k]['P'],allow_pickle=False)
  ms[k]=Model(out,i,k)
 n=0
 for d in sorted((run/'capture'/str(i)).glob('*_blind')):
  locks=j(d/'issued_courses.json');rows={k:j(d/(k+'_cases.json')) for k in 'UT'};need={k:{r['first'][0] for r in rr if 'students' in r} for k,rr in rows.items()};paths={}
  with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
   for line in f:
    v=json.loads(line)
    if v[2]=='episode' and v[3] in need[v[0]]:paths[(v[0],v[3])]=v[9]
  for k,l in locks.items():
   for role in ('precision','learned_precision'):
    w,c,s=ms[k].issue_lesson(l['roots'],l['perms'],role);assert c==l['chosen'] and np.allclose(s,l['scores'])
    for r in rows[k]:
     if 'students' not in r:continue
     z=r['students'][role];q,prep=ms[k].choose_trial(w,paths[k,r['first'][0]],r['g'],r['opts']);assert q==z['q'];wt,pr,nom,old=ms[k].after_trial(prep,r['observed'][str(q)]);assert nom==z['nom'] and old==z['without'] and np.allclose(pr,z['post']) and np.isclose(wt,z['w']) and ms[k].after_confirmation(r['confirmed'][str(nom)][1])==z['keep'];n+=1
 return n
def main():
 run=P/'trial1';out=P/'feedback407b';out.mkdir()
 with ProcessPoolExecutor(6) as ex:count=list(ex.map(one,[(i,out,run) for i in j(run/'start.json')['sources']]))
 put(out/'verification.json',dict(two_variants_checked=sum(count),cases_per_variant=sum(count)//2,environment_calls=0))
 dest=P/'feedback407b.zip'
 with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as f:
  for p in sorted(out.iterdir()):f.write(p,p.name)
  for p in [P/'precision407.py',A/'learner407.py',A/'portable407.py',P/'PROTOCOL.md',A/'USAGE.md']:f.write(p,p.name)
 print(json.dumps(dict(file=dest.name,bytes=dest.stat().st_size,sha256=sha(dest),cases=sum(count)//2)))
if __name__=='__main__':main()

