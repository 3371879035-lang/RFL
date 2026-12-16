from plant509 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run509.py']
 seal(f,files)
def audit(stage):
 go('audit509.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling509.py');audit('P')
  freeze('supp.lock');go('chaintrain509.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample509.py',k)
   if k=='2':go('mix509.py')
   go('train509.py',k)
  go('train509.py','2','control')
  freeze('cv.lock');go('contrast509.py');go('private509.py');go('verifyCV.py')
  freeze('cross.lock');go('cross509.py');go('verifyCross.py')
  if not read('cross.audit')['choice']:go('audit509.py');sys.exit(0)
  freeze('post.lock');go('post509.py');go('sample509.py','3')
  freeze('summary.lock');go('summary509.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')

 if sys.argv[1]=='auto':go('advance509.py')
