from plant529 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run529.py']
 seal(f,files)
def audit(stage):
 go('audit529.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1]=='EP':
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling529.py');audit('P')
 if sys.argv[1]=='train':
  freeze('supp.lock');go('chaintrain529.py')
 if sys.argv[1] in ('T','train'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample529.py',k)
   if k=='2':
    freeze('lockScope.json');go('scope529.py');go('verifyScope.py')
    freeze('align.lock');go('mix529.py')
   go('parallel529.py',k)
 if sys.argv[1] in ('policy','train'):
  freeze('cv.lock');go('contrast529.py');go('private529.py');go('verifyCV.py')
  freeze('post.lock');go('post529.py')
  go('sample529.py','3')
  freeze('summary.lock');go('summary529.py');go('verifyCross.py','summary')
  seal('final.lock',['summary.lock','summary.audit','training.lock','align.lock','cv.fit','post.lock','post.finish','active/post.npz','r.npz','d.npz','s.npz','coverage.json','replica.json','cal.json','training2.json','selection.json'])
