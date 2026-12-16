from plant515 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run515.py']
 seal(f,files)
def audit(stage):
 go('audit515.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling515.py');audit('P')
  freeze('supp.lock');go('chaintrain515.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample515.py',k)
   if k=='2':go('mix515.py')
   go('parallel515.py',k)
 if sys.argv[1] in ('policy','auto'):
  freeze('cv.lock');go('contrast515.py');go('private515.py');go('verifyCV.py')
  freeze('post.lock');go('post515.py')
  go('sample515.py','3')
  freeze('summary.lock');go('summary515.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')
  go('advance515.py')
