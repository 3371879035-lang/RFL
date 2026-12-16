"""Continue under the immutable winning recipe; no checkpoint replacement."""
from plant513 import *
import shutil,subprocess
def call(script,*args):
 print(time.strftime('%H:%M:%S'),script,args,flush=True)
 subprocess.run([sys.executable,'-B','-u',str(D/script),*args],check=True)
def audit(tag):
 subprocess.run([sys.executable,'-B','-u','audit513.py'],cwd=D,check=True)
 if not read('gate'+tag+'.json')['passed']:
  shutil.copyfile('RESULTS.json',D/'RESULTS.json')
  return False
 return True
if __name__=='__main__':
 g=read('gateX.json');assert g['passed']
 winner=g['report']['selected']
 put('choice.json',dict(selected=winner,gate=sha('gateX.json'),checkpoint=sha(winner+'/fit.lock')))
 os.chdir(winner)
 for f in ('choice.json','gateX.json','X.finish','X.seal','X.open'):shutil.copyfile(D/f,f)
 seal('summary.lock',read('locks.json')['summary.lock'])
 call('summary513.py');call('verifyCross.py','summary')
 seal('lockT.json',read('locks.json')['lockT.json']+['fit.lock','choose513.py'])
 call('panelT.py')
 if not audit('T'):sys.exit(0)
 for tag,prev in [('A','T'),('B','A')]:
  seal('lock'+tag+'.json',['gate'+prev+'.json','lock'+prev+'.json','audit513.py','verifyA.py','panel'+tag+'.py','verify'+tag+'.py','fit.lock','stage'+tag+'.md','training.lock','post.lock'])
  call('panel'+tag+'.py')
  if not audit(tag):sys.exit(0)
 print('READY_C')
