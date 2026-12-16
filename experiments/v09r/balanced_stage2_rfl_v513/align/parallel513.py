"""Run the second fixed recipe concurrently on identical inputs, no validation."""
from plant513 import *
import shutil,subprocess
if __name__=='__main__':
 while not Path('mix.finish').exists():time.sleep(5)
 time.sleep(2)
 for f in ['training.lock','mix.seal','mix.finish','lockE.json']:check(f)
 name=Path('align');name.mkdir()
 files=read('locks.json')['training.lock']+['training.lock','mix.plan','mix.grade','mix.finish','mix.seal','mix.open','fit0.pkl','fit1.pkl','fit2.pkl']
 for f in files:shutil.copyfile(f,name/f)
 seal('parallel.lock',['parallel513.py','mix.finish','training.lock']+files)
 subprocess.run([sys.executable,'-B','-u',str(D/'train513.py'),'2'],cwd=name,check=True)
