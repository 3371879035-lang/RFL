"""Same data, identical training schedules. No held-out results opened until BOTH configs committed."""
from plant513 import *
import shutil,subprocess
H=Path(__file__).resolve().parent
def job(script,*args):
 print(time.strftime('%H:%M:%S'),Path.cwd().name,script,args,flush=True)
 subprocess.run([sys.executable,'-B','-u',str(H/script),*args],check=True)
def prepare(name):
 root=H/name;root.mkdir(exist_ok=True)
 for f in H.iterdir():
  if not f.is_file():continue
  if f.suffix in ('.py','.md','.npz','.pkl','.lock','.json') or f.name.startswith(('mix.','cv.')):
   if name=='align' and (f.name.startswith(('base_','cv.')) or f.name=='training2.json'):continue
   if (root/f.name).exists():assert sha(root/f.name)==sha(f)
   else:shutil.copyfile(f,root/f.name)
 os.chdir(root)
 if name=='align':
  if not Path('training2.json').exists():job('train513.py','2')
  assert all(x['align'] for x in read('training2.json'))
  seal('cv.lock',read('locks.json')['cv.lock']+['../cv.finish','../cv.seal'])
  # A replay of precisely the already-committed training data, not a second sampling.
  shutil.copyfile('../cv.plan','cv.plan')
  seal('cv.seal',['cv.plan','cv.lock'])
  put('cv.open',dict(time=time.time(),seal=sha('cv.seal')))
  shutil.copyfile('../cv.grade','cv.grade')
  seal('cv.finish',['cv.open','cv.grade'])
 job('private513.py');job('verifyCV.py')
 seal('post.lock',read('locks.json')['post.lock'])
 job('post513.py')
 Path('active').mkdir();shutil.copyfile('post.npz','active/post.npz')
 put('active/method.json',{k:'late' for k in 'rsd'})
 job('sample513.py','3')
 seal('fit.lock',['active/post.npz','active/method.json','cal.json','r.npz','s.npz','d.npz','post.lock','post.finish','post.seal'])
 os.chdir(H)
if __name__=='__main__':
 check('lockX.json')
 if len(sys.argv)>1:
  prepare(sys.argv[1]);sys.exit(0)
 tasks=[subprocess.Popen([sys.executable,'-B','-u',__file__,k]) for k in ['base','align']]
 codes=[q.wait() for q in tasks];assert codes==[0,0]
 for k in ['base','align']:
  os.chdir(H/k);job('holdout.py','plan');os.chdir(H)
 seal('X.seal',['lockX.json','base/shared.pkl']+[k+'/'+f for k in ['base','align'] for f in ['fit.lock','x.menu','x.flow','x.transfer','cv.fit','cv.audit']])
 put('X.open',dict(time=time.time(),seal=sha('X.seal')))
 for k in ['base','align']:
  os.chdir(H/k);job('holdout.py','grade');os.chdir(H)
 seal('X.finish',['X.open']+[k+'/'+f for k in ['base','align'] for f in ['x.menu.grade','x.transfer.grade']])
