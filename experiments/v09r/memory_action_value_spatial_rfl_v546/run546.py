from stage546 import *
import subprocess
if __name__=='__main__':
 assert carry() and rebuild()
 files=[Path(s) for s in ('space546.py','train546.py','stage546.py','rankstats546.py','extra546.py','natural546.py','calstats546.py','run546.py','audit546.py','PROTOCOL.md','before.sha256','recipe.json','PILOT.md','PILOT_LOCK.json','pilot546.py','pilot_fit.json','exclusive.py','est546.py','use546.py','policy546.cpp','policy546.dll','world546.py','wire546.py','wire.json')]
 files += [legacy/k for k in ('world493.py','kernel.dll','replay.dll','fast493.dll')]+[Path(W.N.__file__),Path(W.W.__file__)]
 put('LOCK.json',{os.path.relpath(p):digest(p) for p in files})
 stamp('protocol locked',digest('LOCK.json'))
 rows=rd('wire.json')
 assert sum(x['cases'] for x in rows['parity'])==104 and sum(x['ref'] for x in rows['rows'])==36
 train(Path('dev'),DEV);select_heads(Path('dev'),DEV)
 evaluate(Path('dev'),DEV,[768,512,512])
 from audit546 import verdict
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM);select_heads(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit546.py'],check=True)
