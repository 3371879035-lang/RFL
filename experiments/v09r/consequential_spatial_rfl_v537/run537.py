from panel537 import *
import subprocess
if __name__=='__main__':
 files=[Path(s) for s in ('space537.py','train537.py','panel537.py','run537.py','audit537.py','PROTOCOL.md','before536.json','policy537.cpp','policy537.dll','world537.py','wire537.py','WIRE.md','wire.json')]
 files += [legacy/k for k in ('world493.py','kernel.dll','replay.dll','fast493.dll')]+[Path(W.N.__file__),Path(W.W.__file__)]
 put('LOCK.json',{os.path.relpath(p):digest(p) for p in files})
 stamp('protocol locked',digest('LOCK.json'))
 rows=rd('wire.json')
 assert sum(x['cases'] for x in rows['parity'])==104 and sum(x['ref'] for x in rows['rows'])==36
 train(Path('dev'),DEV)
 evaluate(Path('dev'),DEV,[768,512,512])
 from audit537 import verdict
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit537.py'],check=True)
