from plant504 import *
import subprocess
def go(*args):
 print(time.strftime("%H:%M:%S"),args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def freeze(f):
 files=read('locks.json')[f]
 if f=='lockE.json':files+=['locks.json','run504.py']
 seal(f,files)
def audit(stage):
 go('audit504.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1]=='EP':
  freeze('lockE.json');go('gateE.py');audit('E')
  freeze('lockP.json');go('ceiling504.py');audit('P')
  freeze('supp.lock');go('chaintrain504.py')
 if sys.argv[1]=='T':
  assert read('gateP.json')['passed']
  freeze('training.lock')
  for k in '012':
   go('sample504.py',k)
   if k=='2':go('mix504.py')
   go('train504.py',k)
  freeze('post.lock');go('post504.py');go('sample504.py','3')
  freeze('lockT.json');go('panelT.py');audit('T')
