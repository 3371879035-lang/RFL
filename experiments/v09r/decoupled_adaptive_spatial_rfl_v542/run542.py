from stage542 import *
import subprocess
if __name__=='__main__':
 assert carry() and rebuild()
 files=[Path(s) for s in ('space542.py','train542.py','stage542.py','rankstats542.py','extra542.py','natural542.py','calstats542.py','run542.py','audit542.py','PROTOCOL.md','before541.json','policy542.cpp','policy542.dll','world542.py','wire542.py','wire.json')]
 files += [legacy/k for k in ('world493.py','kernel.dll','replay.dll','fast493.dll')]+[Path(W.N.__file__),Path(W.W.__file__)]
 put('LOCK.json',{os.path.relpath(p):digest(p) for p in files})
 stamp('protocol locked',digest('LOCK.json'))
 rows=rd('wire.json')
 assert sum(x['cases'] for x in rows['parity'])==104 and sum(x['ref'] for x in rows['rows'])==36
 train(Path('dev'),DEV);select_heads(Path('dev'),DEV)
 evaluate(Path('dev'),DEV,[768,512,512])
 from audit542 import verdict
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM);select_heads(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit542.py'],check=True)
