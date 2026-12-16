from stage541 import *
import subprocess
if __name__=='__main__':
 assert carry() and rebuild()
 files=[Path(s) for s in ('space541.py','train541.py','stage541.py','rankstats541.py','extra541.py','natural541.py','calstats541.py','run541.py','audit541.py','PROTOCOL.md','before540.json','policy541.cpp','policy541.dll','world541.py','wire541.py','wire.json')]
 files += [legacy/k for k in ('world493.py','kernel.dll','replay.dll','fast493.dll')]+[Path(W.N.__file__),Path(W.W.__file__)]
 put('LOCK.json',{os.path.relpath(p):digest(p) for p in files})
 stamp('protocol locked',digest('LOCK.json'))
 rows=rd('wire.json')
 assert sum(x['cases'] for x in rows['parity'])==104 and sum(x['ref'] for x in rows['rows'])==36
 train(Path('dev'),DEV);select_heads(Path('dev'),DEV)
 evaluate(Path('dev'),DEV,[768,512,512])
 from audit541 import verdict
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM);select_heads(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit541.py'],check=True)
