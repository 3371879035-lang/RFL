from plant518 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run518.py']
 seal(f,files)
def audit(stage):
 go('audit518.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling518.py');audit('P')
  freeze('supp.lock');go('chaintrain518.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample518.py',k)
   if k=='2':go('mix518.py')
   go('parallel518.py',k)
 if sys.argv[1] in ('policy','auto'):
  freeze('cv.lock');go('contrast518.py');go('private518.py');go('verifyCV.py')
  freeze('post.lock');go('post518.py')
  go('sample518.py','3')
  freeze('summary.lock');go('summary518.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')
  go('advance518.py')
