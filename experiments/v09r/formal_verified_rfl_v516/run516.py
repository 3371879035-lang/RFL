from plant516 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run516.py']
 seal(f,files)
def audit(stage):
 go('audit516.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling516.py');audit('P')
  freeze('supp.lock');go('chaintrain516.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample516.py',k)
   if k=='2':go('mix516.py')
   go('parallel516.py',k)
 if sys.argv[1] in ('policy','auto'):
  freeze('cv.lock');go('contrast516.py');go('private516.py');go('verifyCV.py')
  freeze('post.lock');go('post516.py')
  go('sample516.py','3')
  freeze('summary.lock');go('summary516.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')
  go('advance516.py')
