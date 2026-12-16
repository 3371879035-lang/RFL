from stage539 import *
import subprocess
if __name__=='__main__':
 assert carry() and rebuild() and all(digest(k)==h for k,h in rd('E_LOCK.json').items())
 files=[Path(s) for s in ('space539.py','train539.py','stage539.py','rankstats539.py','probe539.py','GATE_E.md','E_LOCK.json','E.json','E_rows.json','run539.py','audit539.py','PROTOCOL.md','before538.json','policy539.cpp','policy539.dll','world539.py','wire539.py','wire.json')]
 files += [legacy/k for k in ('world493.py','kernel.dll','replay.dll','fast493.dll')]+[Path(W.N.__file__),Path(W.W.__file__)]
 put('LOCK.json',{os.path.relpath(p):digest(p) for p in files})
 stamp('protocol locked',digest('LOCK.json'))
 rows=rd('wire.json')
 assert sum(x['cases'] for x in rows['parity'])==104 and sum(x['ref'] for x in rows['rows'])==36
 train(Path('dev'),DEV);select_heads(Path('dev'),DEV)
 evaluate(Path('dev'),DEV,[768,512,512])
 from audit539 import verdict
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM);select_heads(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit539.py'],check=True)
