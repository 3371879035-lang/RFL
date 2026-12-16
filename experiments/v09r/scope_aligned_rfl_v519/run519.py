from plant519 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run519.py']
 seal(f,files)
def audit(stage):
 go('audit519.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling519.py');audit('P')
  freeze('supp.lock');go('chaintrain519.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample519.py',k)
   if k=='2':
    freeze('lockS.json');go('scope519.py');go('verifyScope.py')
    freeze('align.lock');go('mix519.py')
   go('parallel519.py',k)
 if sys.argv[1] in ('policy','auto'):
  freeze('cv.lock');go('contrast519.py');go('private519.py');go('verifyCV.py')
  freeze('post.lock');go('post519.py')
  go('sample519.py','3')
  freeze('summary.lock');go('summary519.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')
  go('advance519.py')
