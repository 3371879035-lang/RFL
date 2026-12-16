from plant522 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run522.py']
 seal(f,files)
def audit(stage):
 go('audit522.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1]=='EP':
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling522.py');audit('P')
 if sys.argv[1]=='train':
  freeze('supp.lock');go('chaintrain522.py')
 if sys.argv[1] in ('T','train'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample522.py',k)
   if k=='2':
    freeze('lockScope.json');go('scope522.py');go('verifyScope.py')
    freeze('align.lock');go('mix522.py')
   go('parallel522.py',k)
 if sys.argv[1] in ('policy','train'):
  freeze('cv.lock');go('contrast522.py');go('private522.py');go('verifyCV.py')
  freeze('post.lock');go('post522.py')
  go('sample522.py','3')
  freeze('summary.lock');go('summary522.py');go('verifyCross.py','summary')
  seal('final.lock',['summary.lock','summary.audit','training.lock','align.lock','cv.fit','post.lock','post.finish','active/post.npz','r.npz','d.npz','s.npz','coverage.json','replica.json','cal.json','training2.json','selection.json'])
