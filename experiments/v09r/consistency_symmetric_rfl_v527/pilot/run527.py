from plant527 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run527.py']
 seal(f,files)
def audit(stage):
 go('audit527.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1]=='EP':
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling527.py');audit('P')
 if sys.argv[1]=='train':
  freeze('supp.lock');go('chaintrain527.py')
 if sys.argv[1] in ('T','train'):
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample527.py',k)
   if k=='2':
    freeze('lockScope.json');go('scope527.py');go('verifyScope.py')
    freeze('align.lock');go('mix527.py')
   go('parallel527.py',k)
 if sys.argv[1] in ('policy','train'):
  freeze('cv.lock');go('contrast527.py');go('private527.py');go('verifyCV.py')
  freeze('post.lock');go('post527.py')
  go('sample527.py','3')
  freeze('summary.lock');go('summary527.py');go('verifyCross.py','summary')
  seal('final.lock',['summary.lock','summary.audit','training.lock','align.lock','cv.fit','post.lock','post.finish','active/post.npz','r.npz','d.npz','s.npz','coverage.json','replica.json','cal.json','training2.json','selection.json'])
