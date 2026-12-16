"""Pre-registered equal budgets; stagger processes to avoid concurrent memory peaks."""
from plant529 import *
import shutil,subprocess
def setup(folder,config):
 p=Path(folder);p.mkdir()
 for f in [*Path('.').glob('*.py'),*Path('.').glob('*.md'),Path('gateE.json'),Path('gateP.json'),Path('locks.json'),Path('choice.json')]:
  shutil.copyfile(f,p/f.name)
 put(p/'roots.json',config['roots']);put(p/'extra.json',config['extra']);put(p/'replica.json',dict(seed=config['seed']));put(p/'space_roots.json',{})
 os.chdir(p)
 seal('lockE.json',[f.name for f in Path('.').iterdir() if f.is_file()]+['../lockE.json','../lockP.json'])
 seal('lockP.json',['lockE.json','gateP.json','gateE.json'])
 os.chdir('..')
if __name__=='__main__':
 subprocess.run([sys.executable,'-B','-u','run529.py','EP'],check=True)
 if not Path('gateP.json').is_file() or not read('gateP.json')['passed']:sys.exit(0)
 design=read('design.json');pool=[]
 for k in ('rep1','rep2','rep3'):setup(k,design[k])
 for k in ('rep1','rep2','rep3'):
  f=open(k+'.log','x',encoding='utf8')
  print(time.strftime('%H:%M:%S'),'start',k,flush=True)
  p=Path(k).resolve()
  pool.append(subprocess.Popen([sys.executable,'-B','-u','run529.py','train'],cwd=p,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,RFL_CPU='5',TEMP=str(p),TMP=str(p))))
  if k!='rep3':time.sleep(300)
 result=[p.wait() for p in pool]
 print(time.strftime('%H:%M:%S'),result)
 assert result==[0,0,0]
