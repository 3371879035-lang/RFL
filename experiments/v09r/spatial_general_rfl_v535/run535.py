from panel535 import *
import subprocess
if __name__=='__main__':
 files=[Path(s) for s in ('space535.py','train535.py','panel535.py','run535.py','audit535.py','PROTOCOL.md','before534.json')]
 files += [legacy/k for k in ('world493.py','kernel.dll','replay.dll','fast493.dll')]+[Path(W.N.__file__),Path(W.W.__file__)]
 put('LOCK.json',{os.path.relpath(p):digest(p) for p in files})
 stamp('protocol locked',digest('LOCK.json'))
 with Pool(8) as pool:
  rows=list(pool.map(W.parity,[root(DEV,1,i) for i in range(8)]))
 put('parity.json',rows);stamp('native parity',sum(x['frames'] for x in rows))
 train(Path('dev'),DEV)
 evaluate(Path('dev'),DEV,[768,512,512])
 from audit535 import verdict
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit535.py'],check=True)
