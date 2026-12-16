from plant514 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run514.py']
 seal(f,files)
def audit(stage):
 go('audit514.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling514.py');audit('P')
  freeze('supp.lock');go('chaintrain514.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample514.py',k)
   if k=='2':go('mix514.py')
   go('train514.py',k)
 if sys.argv[1] in ('policy','auto'):
  freeze('cv.lock');go('contrast514.py');go('private514.py');go('verifyCV.py')
  freeze('post.lock');go('post514.py')
  go('sample514.py','3')
  freeze('summary.lock');go('summary514.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')
  go('advance514.py')
