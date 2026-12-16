from pathlib import Path
import os,sys,hashlib,zipfile,tempfile,json,gzip
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
P=Path(__file__).resolve().parent;OLD=P.parent/'discriminating_trials_v409'
def j(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 name=sys.argv[1];out=P/name;src=P/'fit1';B=P/'blind1';ids=j(B/'start.json')['sources'];assert j(B/'audited.json')['sources']
 loc={};base=OLD/'feedback409.zip';assert sha(base)==j(OLD/'feedback409.verification.json')['sha256']
 with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z,zipfile.ZipFile(base) as pre:
  for k in ('agent409.py','learner407.py','inquiry409.py','history409.py'):z.writestr(k,pre.read(k))
  for i in ids:
   for k in 'UT':
    pref=f'{i}_{k}';z.writestr(pref+'.npz',pre.read(pref+'.npz'))
    for tier in ('full','archive'):
     file=src/'models'/str(i)/(k+'_'+tier+'.npz');nm=pref+'_'+tier+'.npz';z.write(file,nm);loc[nm]=sha(file)
  for n in ('actor410.py','reader410.py','USE.md','MODEL.md','PROTOCOL.md','READOUT.md'):z.write(P/n,n)
  z.writestr('provenance.json',json.dumps(dict(parent=sha(base),fitted=loc,frozen=sha(src/'exit.json')),indent=2))
 with tempfile.TemporaryDirectory() as t:
  with zipfile.ZipFile(out) as z:z.extractall(t)
  sys.path.insert(0,t);from actor410 import Actor
  import reader410,agent409;assert all(Path(m.__file__).resolve().parent==Path(t).resolve() for m in (reader410,agent409))
  count=0;choices=0
  for i in ids:
   acts={k:Actor(t,i,k) for k in 'UT'}
   for dp in sorted((B/'capture'/str(i)).glob('*_blind')):
    tr={}
    with gzip.open(dp/'native.jsonl.gz','rb') as f:
     for row in f:
      if b',"ordinary","episode",' in row:
       x=json.loads(row);tr[x[0],x[4]]=x[9]
    for k in 'UT':
     for r in j(dp/(k+'_cases.json')):
      if 'q' not in r:continue
      count+=1;dec=acts[k].after_failure(tr[k,r['h']],r['g'],r['opts'])
      for role,target in r['q'].items():
       s=dec.start(role);assert s.q==target;a=s.after_probe(r['obs']['y'][str(s.q)]);assert a==r['nom'][role] and s.after_two_whole_tests(r['one']['y'][str(a)],r['two']['y'][str(a)])==r['keep'][role];choices+=1
 res=dict(bytes=out.stat().st_size,sha256=sha(out),independent_new_roots=count,roles_times_roots=choices,simulated_new_episodes=0)
 with out.with_suffix('.verification.json').open('x',encoding='utf8') as f:json.dump(res,f,indent=2)
 print(res)
if __name__=='__main__':main()

