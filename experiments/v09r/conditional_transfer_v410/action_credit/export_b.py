from pathlib import Path
import os,sys,hashlib,zipfile,json,gzip,tempfile
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
B=Path(__file__).resolve().parent;P=B.parent
def j(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 src=P/'feedback410.zip';assert sha(src)==j(P/'feedback410.verification.json')['sha256'];test=B/'test1';assert (test/'result.json').exists();ids=j(test/'start.json')['sources']
 out=B/'feedback410b.zip'
 with zipfile.ZipFile(src) as old,zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for nm in old.namelist():z.writestr(nm,old.read(nm))
  for nm in ('router410b.py','actor410b.py','EXPORT.md'):z.write(B/nm,nm)
  z.write(B/'PROTOCOL.md','ACTION_PROTOCOL.md');z.write(B/'router1'/'route.npz','route410b.npz')
  z.writestr('action_provenance.json',json.dumps(dict(base_sha256=sha(src),head=sha(B/'router1'/'route.npz'),training=sha(B/'router1'/'training.json'),result=sha(test/'result.json'))))
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(out) as z:z.extractall(td)
  sys.path.insert(0,td);import actor410b,router410b;assert all(Path(m.__file__).resolve().parent==Path(td).resolve() for m in (actor410b,router410b))
  n=0;total=0
  for i in ids:
   models={k:actor410b.FeedbackActor(td,i,k) for k in 'UT'}
   for dp in sorted((test/'capture'/str(i)).glob('*_blind')):
    tr={}
    with gzip.open(dp/'native.jsonl.gz','rb') as f:
     for l in f:
      if b',"ordinary","episode",' in l:
       row=json.loads(l);tr[row[0],row[4]]=row[9]
    for k in 'UT':
     for r in j(dp/(k+'_cases.json')):
      if 'q' not in r:continue
      n+=1;ready=models[k].after_failure(tr[k,r['h']],r['g'],r['opts'])
      for name,want in r['q'].items():
       s=ready.start(name);assert s.q==want;a=s.after_probe(r['obs']['y'][str(want)]);assert a==r['nom'][name] and s.after_two_whole_tests(r['one']['y'][str(a)],r['two']['y'][str(a)])==r['keep'][name];total+=1
 r=dict(bytes=out.stat().st_size,sha256=sha(out),new_held_failure_roots=n,matched_complete_decisions=total,new_episodes=0)
 with (B/'bundle_verified.json').open('x',encoding='utf8') as f:json.dump(r,f,indent=2)
 print(r)
if __name__=='__main__':main()

