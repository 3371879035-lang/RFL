"""Calibration, one fixed cross-design and sequential preregistered gates."""
from plant526 import *
import subprocess
REPS=['rep1','rep2','rep3']
def process(mode,folder='.',cpu=10):
 print(time.strftime('%H:%M:%S'),folder,mode,flush=True)
 return subprocess.Popen([sys.executable,'-B','-u',str(D/'ensembleExact.py'),mode],cwd=folder,env=dict(os.environ,RFL_CPU=str(cpu)))
def one(mode):assert process(mode).wait()==0
def audit(cached=True):
 subprocess.run([sys.executable,'-B','-u','audit526.py']+(['--cached'] if cached else []),check=True)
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
 assert read('gateP.json')['passed']
 check('lockE.json');check('lockP.json')
 check('erratum.lock');check('entry.lock')
 files=['entry.lock','erratum.lock','lockE.json','gateP.json','lockP.json','design.json','roots.json']+[f.name for f in Path('.').glob('*.py')]
 for k in REPS:
  os.chdir(k);check('final.lock');os.chdir('..')
  files+=[k+'/'+n for n in ('final.lock','coverage.json','r2.npz','s2.npz','d2.npz','r.npz','s.npz','d.npz','active/post.npz')]
 put('coverage.json',{n:{a:np.mean([read(k+'/coverage.json')[n][a] for k in REPS],axis=0) for a in '012'} for n in ['baseline','table']})
 seal('post.lock',files+['coverage.json'])
 one('post')
 subprocess.run([sys.executable,'-B','-u','checkChoice.py'],check=True)
 freeze=['post.lock','post.seal','post.finish','post.npz','active/post.npz','coverage.json','trial.finish','trial.checked','active/method.json']
 seal('training.done',freeze)
 for tag,prev in zip('TAB',['training.done','gateT.json','gateA.json']):
  check('post.lock')
  seal('lock'+tag+'.json',freeze+[prev,'training.done'])
  if tag=='T':block('T')
  else:one(tag)
  audit(tag!="T")
  if tag=="T":seal("training.checked",["training.audit","training.done","T.finish"])
  if not read('gate'+tag+'.json')['passed']:sys.exit()
 print('READY_C')
