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
 go('win/check.py')
 if not read('gate'+stage+'.json')['passed']:sys.exit(0)
if __name__=='__main__':
 if sys.argv[1]=='S':
  assert read('gateP.json')['passed'] and not Path('S.plan').exists()
  check('training.lock');check('lockE.json')
  seal('lockScope.json',read('locks.json')['lockS.json']+['run_win.py','advance_win.py','win/scope519.py','win/verifyScope.py','win/check.py','ERRATUM.md','run.log','fit2.pkl'])
  go('win/scope519.py');go('win/verifyScope.py')
  seal('align.lock',[x.replace('lockS.json','lockScope.json') for x in read('locks.json')['align.lock']])
  go('mix519.py');go('parallel519.py','2')
 if sys.argv[1] in ('policy','S'):
  freeze('cv.lock');go('contrast519.py');go('private519.py');go('verifyCV.py')
  freeze('post.lock');go('post519.py')
  go('sample519.py','3')
  freeze('summary.lock');go('summary519.py');go('verifyCross.py','summary')
  freeze('lockT.json');go('panelT.py');audit('T')
  go('advance_win.py')
