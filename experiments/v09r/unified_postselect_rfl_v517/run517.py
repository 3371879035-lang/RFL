from plant517 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run517.py']
 seal(f,files)
def audit(stage):
 go('audit517.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling517.py');audit('P')
  freeze('supp.lock');go('chaintrain517.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample517.py',k)
   if k=='2':go('mix517.py')
   go('parallel517.py',k)
 if sys.argv[1] in ('policy','auto'):
  freeze('cv.lock');go('contrast517.py');go('private517.py');go('verifyCV.py')
  freeze('post.lock');go('post517.py')
  go('sample517.py','3')
  freeze('summary.lock');go('summary517.py');go('verifyCross.py','summary')
  freeze('lockG.json');go('revision517.py');go('verifyRevision.py')
  freeze('lockT.json');go('panelT.py');audit('T')
  go('advance517.py')
