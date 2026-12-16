from stage538 import *
from verified.rankfix538 import choose_head
from verified.audit538 import verdict
import subprocess
def checkrow(arg):
 rootbase,i=arg
 rec=rankcase(arg)
 rec['root']=root(rootbase,14,i,True)
 return rec
def resume(out,base):
 path=out/'headfit.gz'
 jobs=[(base,i) for i in range(384)]
 with Pool(11,initializer=init,initargs=(out,)) as p:
  if not path.exists():writejob(p,path,rankcase,jobs,384)
  writejob(p,out/'headverified.gz',checkrow,jobs,384)
 rows=list(readlog(out/'headverified.gz'))
 assert [{k:v for k,v in row.items() if k!='root'} for row in rows]==list(readlog(path))
 choices=choose_head(rows,base);put(out/'heads.json',choices)
 put(out/'REPAIR_SEAL.json',dict(original=digest(path),verified=digest(out/'headverified.gz'),choices=digest(out/'heads.json')))
 stamp('replay exact',len(rows),choices)
if __name__=='__main__':
 configure(rd('pilot/selection.json')['choice'])
 assert all(digest(p)==h for p,h in rd('LOCK.json').items())
 out=Path('dev')
 assert not list(out.glob('commit*')) and not (out/'heads.json').exists()
 put('REPAIR_LOCK.json',{s:digest(s) for s in ['LOCK.json','resume538.py','verified/audit538.py','verified/rankfix538.py','dev/terminal.json','dev/calibration.json','dev/headfit.gz']})
 resume(out,DEV)
 evaluate(out,DEV,[768,512,512])
 d=verdict()
 if d['status']=='ADVANCE':
  sizes=d['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=d['dev']['seal']))
  train(Path('formal'),FORM);resume(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','verified/audit538.py'],check=True)
