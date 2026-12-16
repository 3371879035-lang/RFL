from plant511 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run511.py']
 seal(f,files)
def audit(stage):
 go('audit511.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling511.py');audit('P')
  freeze('supp.lock');go('chaintrain511.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample511.py',k)
   if k=='2':go('mix511.py')
   go('train511.py',k)
  go('train511.py','2','control')
  freeze('cv.lock');go('contrast511.py');go('private511.py');go('verifyCV.py')
  freeze('post.lock');go('post511.py');go('sample511.py','3')
  freeze('summary.lock');go('summary511.py');go('verifyCross.py','summary')
  print('REFERENCE_COMPLETE',flush=True)

 if sys.argv[1]=='auto':go('factor511.py')
