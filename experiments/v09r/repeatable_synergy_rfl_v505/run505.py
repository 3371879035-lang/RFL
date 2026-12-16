from plant505 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run505.py']
 seal(f,files)
def audit(stage):
 go('audit505.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling505.py');audit('P')
  freeze('supp.lock');go('chaintrain505.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample505.py',k)
   if k=='2':go('mix505.py')
   go('train505.py',k)
  freeze('post.lock');go('post505.py');go('sample505.py','3')
  freeze('lockT.json');go('panelT.py');audit('T')

 if sys.argv[1]=='auto':go('advance505.py')
