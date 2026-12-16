from plant512 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run512.py']
 seal(f,files)
def audit(stage):
 go('audit512.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1] in ('EP','auto'):
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling512.py');audit('P')
  freeze('supp.lock');go('chaintrain512.py')
 if sys.argv[1] in ('T','auto'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample512.py',k)
   if k=='2':go('mix512.py')
   go('train512.py',k)
  go('train512.py','2','control')
  freeze('cv.lock');go('contrast512.py');go('private512.py');go('verifyCV.py')
  freeze('post.lock');go('post512.py')
  freeze('lockX.json');go('matrix512.py');audit('X')
  go('sample512.py','3')
  freeze('summary.lock');go('summary512.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')

 if sys.argv[1]=='auto':go('advance512.py')
