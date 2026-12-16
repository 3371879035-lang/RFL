from panel_resume535 import *
import subprocess
def finish(pair):
 i,row=pair;r=root(DEV,22,i)
 assert row['shifts']==shifts(r,8,i)
 for b,s in enumerate(row['shifts']):
  c=W.context(r,0,s);o=W.incumbent(c);v=play(c,10000*b,o)
  record=trace([packet(o,v,b)],b)
  assert all(row[a][b][1][0][:6]==[list(o),*record[1:]] for a in 'rsdmc')
 row['root']=r
 ans=grade((2,row));ans['verified_blocks']=8
 return ans
if __name__=='__main__':
 d=Path('dev')
 assert digest(d/'SEAL.json')=='d536be8dea83ff9673ae1cad0c1b679a8fa0a93912612841883ab32721ab12c1'
 assert all(digest(d/k)==v for k,v in rd(d/'SEAL.json').items())
 assert not list(readlog(d/'grade2.gz'))
 put('RESUME.json',{k:digest(k) for k in ('resume535.py','panel_resume535.py','audit_resume535.py','LOCK.json','dev/SEAL.json','dev/grade0.gz','dev/grade1.gz','dev/grade2.gz','dev/OPEN.json')})
 with Pool(11) as pool:
  writejob(pool,d/'grade2.resume.gz',finish,enumerate(readlog(d/'commit2.gz')),512)
 from audit_resume535 import verdict
 res=verdict()
 if res['status']=='ADVANCE':
  sizes=res['dev']['plan']
  put('FORMAL.json',dict(sizes=sizes,lock=digest('LOCK.json'),dev=res['dev']['seal']))
  train(Path('formal'),FORM)
  evaluate(Path('formal'),FORM,sizes)
 subprocess.run([sys.executable,'-B','audit_resume535.py'],check=True)
