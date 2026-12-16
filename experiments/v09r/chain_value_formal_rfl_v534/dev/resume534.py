from plant534 import *
import subprocess
def corrected(p):
 src=(p/'train534.py').read_bytes()
 a=b'cases=raw("L.data")'
 b=b'cases=__import__("plant534").raw("L.data")'
 assert src.count(a)==1
 return src.replace(a,b)
if __name__=='__main__':
 files=['resume534.py','lockE.json']
 reps=[Path('rep'+str(j)) for j in (1,2,3)]
 for p in reps:
  assert not list(p.glob('base_?2.npz'))
  (p/'fixed_train.py').open('xb').write(corrected(p))
  (p/'fixed_parallel.py').open('xb').write((p/'parallel534.py').read_bytes().replace(b'train534.py',b'fixed_train.py'))
  files+=[p/'fixed_train.py',p/'fixed_parallel.py',p/'lockE.json']
 seal('correction.lock',files)
 pool=[]
 for p in reps:
  while 'UnboundLocalError' not in Path(p.name+'.log').read_text(encoding='utf8',errors='replace') or 'subprocess.CalledProcessError' not in Path(p.name+'.log').read_text(encoding='utf8',errors='replace'):
   time.sleep(8)
  assert not list(p.glob('base_?2.npz'))
  assert (p/'scope.audit').exists()
  print(time.ctime(),p,flush=True)
  log=open(p.name+'.continue.log','x',encoding='utf8')
  env=dict(os.environ,RFL_CPU='5',TMP=str(p.resolve()),TEMP=str(p.resolve()))
  pool.append(subprocess.Popen([sys.executable,'-B','-u','-c',"import subprocess as sp,sys; [sp.run([sys.executable,'-B','-u',t,k],check=True) for t,k in [('fixed_parallel.py','2'),('run534.py','policy')]]"],cwd=p,env=env,stdout=log,stderr=subprocess.STDOUT))
 rc=[u.wait() for u in pool]
 print(time.ctime(),rc,flush=True)
 assert not any(rc)
 check('correction.lock')
 seal('corrected.finish',['correction.lock']+[p/n for p in reps for n in ('final.lock','training2.json','S.finish')])
 for script in ['progress534.py','complete534.py']:
  if not Path('RESULTS.json').exists():subprocess.run([sys.executable,'-B','-u',script],check=True)
