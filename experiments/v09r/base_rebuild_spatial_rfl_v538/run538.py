from stage538 import *
import subprocess
if __name__=='__main__':
 configure(rd('pilot/selection.json')['choice'])
 files=[Path(s) for s in ('space538.py','train538.py','stage538.py','panel538.py','rankstats538.py','select538.py','pilot/selection.json','pilot/lock.json','run538.py','audit538.py','PROTOCOL.md','before537.json','policy538.cpp','policy538.dll','world538.py','wire538.py','wire.json')]
 files += [legacy/k for k in ('world493.py','kernel.dll','replay.dll','fast493.dll')]+[Path(W.N.__file__),Path(W.W.__file__)]
 put('LOCK.json',{os.path.relpath(p):digest(p) for p in files})
 stamp('protocol locked',digest('LOCK.json'))
 rows=rd('wire.json')
 assert sum(x['cases'] for x in rows['parity'])==104 and sum(x['ref'] for x in rows['rows'])==36
 train(Path('dev'),DEV);select_heads(Path('dev'),DEV)
 evaluate(Path('dev'),DEV,[768,512,512])
 from audit538 import verdict
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM);select_heads(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit538.py'],check=True)
