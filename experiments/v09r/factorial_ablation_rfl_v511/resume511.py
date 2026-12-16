"""Resume before F data collection; only replace dict slicing for attaching immutable inputs."""
from alt511 import *
if __name__=='__main__':
 names=['00','10','11_gen']
 check('presets.lock');check('alternates.lock');check('post.seal')
 assert not Path('lockF.json').exists()
 seal('restart.lock',['presets.lock','ref.log','resume511.py'])
 def init(n):
  for f in ['cv.plan','cv.grade','cv.finish','cv.seal','cv.open','cv.lock','roots.json','gateE.json','training.lock',*read('training.lock')['files']]:
   if not (Path(n)/f).exists():attach(n,[f])
   assert sha(Path(n)/f)==sha(f)
  run(n,['private511.py'])
 with ThreadPoolExecutor(3) as ex:list(ex.map(init,names))
 for n in names:
  run(n,['match511.py'])
  run(n,['sample511.py','3'])
 seal('prepared.json',['presets.lock','restart.lock']+[str(Path(k)/n) for k in names for n in ('training2.json','cv.fit','selection.json','post.lock','post.seal','post.finish','cal.json','r.npz','s.npz','d.npz')])
 subprocess.run([sys.executable,'-B','-u','factor511.py'],check=True)
