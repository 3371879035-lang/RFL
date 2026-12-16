from panel536 import *
import subprocess
if __name__=='__main__':
 files=[Path(s) for s in ('space536.py','train536.py','panel536.py','run536.py','audit536.py','PROTOCOL.md','before535.json','policy536.cpp','policy536.dll','world536.py','wire536.py','WIRE.md','wire.json')]
 files += [legacy/k for k in ('world493.py','kernel.dll','replay.dll','fast493.dll')]+[Path(W.N.__file__),Path(W.W.__file__)]
 put('LOCK.json',{os.path.relpath(p):digest(p) for p in files})
 stamp('protocol locked',digest('LOCK.json'))
 rows=rd('wire.json')
 assert sum(x['cases'] for x in rows['parity'])==104 and sum(x['ref'] for x in rows['rows'])==36
 train(Path('dev'),DEV)
 evaluate(Path('dev'),DEV,[768,512,512])
 from audit536 import verdict
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit536.py'],check=True)
