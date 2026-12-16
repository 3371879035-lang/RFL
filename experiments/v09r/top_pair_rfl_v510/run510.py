from plant510 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run510.py']
 seal(f,files)
def audit(stage):
 go('audit510.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling510.py');audit('P')
  freeze('supp.lock');go('chaintrain510.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample510.py',k)
   if k=='2':go('mix510.py')
   go('train510.py',k)
  go('train510.py','2','control')
  freeze('cv.lock');go('contrast510.py');go('private510.py');go('verifyCV.py')
  freeze('post.lock');go('post510.py');go('sample510.py','3')
  freeze('summary.lock');go('summary510.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')

 if sys.argv[1]=='auto':go('advance510.py')
