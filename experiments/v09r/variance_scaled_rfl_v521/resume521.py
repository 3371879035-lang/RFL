"""Calibration, one fixed cross-design and sequential preregistered gates."""
from plant521 import *
import subprocess
REPS=['rep1','rep2','rep3']
def process(mode,folder='.',cpu=10):
 print(time.strftime('%H:%M:%S'),folder,mode,flush=True)
 return subprocess.Popen([sys.executable,'-B','-u',str(D/'ensemble521.py'),mode],cwd=folder,env=dict(os.environ,RFL_CPU=str(cpu)))
def one(mode):assert process(mode).wait()==0
def audit(cached=True):
 subprocess.run([sys.executable,'-B','-u','checked/check.py']+(['--cached'] if cached else []),check=True)
def block(tag):
 paths=REPS+['.'] if tag=='V' else ['.']
 def apply(s):
  if tag=='V':
   for group in [paths[:2],paths[2:]]:
    procs=[process(tag+s,d,5) for d in group]
    assert all(p.wait()==0 for p in procs)
  else:one(tag+s)
 def listing(suffixes):
  return [str(Path(f)/(tag+'.'+k)) for f in paths for k in suffixes]
 apply('plan')
 seal(tag+'.seal',['lock'+tag+'.json']+listing(['cover','plan','transfer']))
 put(tag+'.open',dict(time=time.time(),seal=sha(tag+'.seal')))
 apply('score')
 seal(tag+'.finish',[tag+'.open']+listing(['endgrade','cgrade','grade']))
if __name__=='__main__':
 check('checked.lock')
 freeze=['post.lock','post.seal','post.finish','post.npz','active/post.npz','coverage.json','checked.lock']
 audit(False)
 seal('V.checked',['V.audit','lockV.json','V.seal','V.finish','V.open'])
 print(time.strftime('%H:%M:%S'),'V ok; T',flush=True)
 for tag,prev in zip('TAB',['V.checked','gateT.json','gateA.json']):
  check('post.lock')
  seal('lock'+tag+'.json',freeze+[prev,'V.checked'])
  if tag=='T':block('T')
  else:one(tag)
  audit()
  if not read('gate'+tag+'.json')['passed']:sys.exit()
 print('READY_C')
