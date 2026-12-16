from plant520 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run520.py']
 seal(f,files)
def audit(stage):
 go('audit520.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling520.py');audit('P')
  freeze('supp.lock');go('chaintrain520.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample520.py',k)
   if k=='2':
    freeze('lockScope.json');go('scope520.py');go('verifyScope.py')
    freeze('align.lock');go('mix520.py')
   go('parallel520.py',k)
 if sys.argv[1] in ('policy','auto'):
  freeze('cv.lock');go('contrast520.py');go('private520.py');go('verifyCV.py')
  freeze('post.lock');go('post520.py')
  go('sample520.py','3')
  freeze('summary.lock');go('summary520.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')
  go('advance520.py')
