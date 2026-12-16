from plant506 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run506.py']
 seal(f,files)
def audit(stage):
 go('audit506.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling506.py');audit('P')
  freeze('supp.lock');go('chaintrain506.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample506.py',k)
   if k=='2':go('mix506.py')
   go('train506.py',k)
  go('train506.py','2','control')
  freeze('cv.lock');go('contrast506.py');go('private506.py');go('verifyCV.py')
  freeze('post.lock');go('post506.py');go('sample506.py','3')
  freeze('lockT.json');go('panelT.py');audit('T')

 if sys.argv[1]=='auto':go('advance506.py')
