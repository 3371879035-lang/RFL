"""Independent v532 numerical audit entry point. No simulator, model or policy."""
from pathlib import Path
import json,sys,hashlib,os,subprocess
here=Path(__file__).resolve().parent
os.chdir(here)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
assert __debug__
def read(p):return json.loads(Path(p).read_bytes())
def sha(f):
 with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def check():
 old=Path('../preserved_nomination_formal_rfl_v531')
 before=read('before531.json')
 assert len(before)==84 and {f.relative_to(old).as_posix():sha(f) for f in old.rglob('*') if f.is_file()}==before
 assert before['SHA256SUMS.txt']=='42f232ff90640d8bdf3d39713342fc67c6b1979dd06d06677d288e583e047c3d'
 assert sha('PROTOCOL.md')==sha('dev/PROTOCOL.md')
def run(*args,cwd='.'):
 subprocess.run([sys.executable,'-B','-u',*args],cwd=cwd,check=True)
if __name__=='__main__':
 check()
 run('audit532.py',cwd='dev')
 m=read('dev/design.json')
 if Path('dev/training.done').exists():
  for arm in 'rsd':
   steps=n=params=0
   for k in range(1,4):
    d=Path('dev/rep'+str(k))
    stats=[next(x for x in read(d/f'training{i}.json') if x['arm']==arm) for i in range(3)]
    n+=len(read(d/'roots.json')['fit']);params+=stats[-1]['params']
    steps+=sum(x['updates'] for x in stats)+read(d/'selection.json')['updates_per_fit']
   assert (n,params,steps)==(3072,721488,8430)
 run('explain532.py')
 if Path('dev/RESULTS.json').is_file():
  result=Path('dev/RESULTS.json');assert read(result)['decision'].startswith('STOP_')
 else:
  assert read('dev/power.json')['passed']
  run('audit_final.py',cwd='formal')
  result=Path('formal/RESULTS.json')
 if Path('RESULTS.json').exists():assert sha(result)==sha('RESULTS.json')
 else:Path('RESULTS.json').open('xb').write(result.read_bytes())
 check()
 print('VERIFIED',read(result)['decision'],sha(result))
