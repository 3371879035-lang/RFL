"""Training controls: the data/choice recipe are immutable; no F/T evaluation data in fit."""
from plant511 import *
from concurrent.futures import ThreadPoolExecutor
import subprocess,shutil
def run(name,cmd):
 print(time.strftime('%H:%M:%S'),name,cmd,flush=True)
 with open(name+'/train.log','a',encoding='utf8') as log:
  subprocess.run([sys.executable,'-B','-u',str(D/cmd[0]),*cmd[1:]],env={**os.environ,'CONFIG511':name},cwd=D/name,stdout=log,stderr=subprocess.STDOUT,check=True)
def attach(name,items):
 for f in items:
  os.link(D/f,D/name/f)
def base(name):
 Path(name).mkdir()
 attach(name,['fit0.pkl','fit1.pkl','fit2.pkl','support.pkl','mix.plan','mix.grade','coverage.json'])
 if name=='11_gen':
  attach(name,['base_'+n+'2.npz' for n in 'rsd']+['training2.json','split.pkl'])
 else:
  run(name,['train511.py','2'])
def finish(name):
 attach(name,['cv.plan','cv.grade','cv.finish','cv.seal','cv.open','cv.lock','roots.json','gateE.json','training.lock',*read('training.lock')['files'][:1]])
 # sample511 (temperature step) checks every input from the original training lock.
 for f in read('training.lock')['files']:
  if not (Path(name)/f).exists():attach(name,[f])
 run(name,['private511.py'])
if __name__=='__main__':
 names=['00','10','11_gen']
 if sys.argv[1]=='base':
  check('mix.finish')
  seal('alternates.lock',['alt511.py','mix.finish','fit0.pkl','fit1.pkl','fit2.pkl','support.pkl','mix.plan','mix.grade','train511.py','private511.py'])
  with ThreadPoolExecutor(2) as ex:list(ex.map(base,names[:2]))
 else:
  check('alternates.lock');check('cv.fit');base(names[2])
  with ThreadPoolExecutor(3) as ex:list(ex.map(finish,names))
  print('PRIVATE COMPLETE')
