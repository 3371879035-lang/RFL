from pathlib import Path
import sys,os,json,zipfile,tempfile,hashlib,gzip,ast,io
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
P=Path(__file__).resolve().parent;V8=P.parent/'practice_allocation_v408';V7=P.parent/'sleep_lessons_v407'
def j(p):return json.loads(p.read_bytes())
def main():
 A,BC,O,out=[P/n for n in sys.argv[1:5]];C=P/sys.argv[5] if len(sys.argv)>5 else None
 for st in ([A,BC,O,C] if C else [A,BC,O]):assert j(st/'exit.json')['complete'] and (st/'audited.json').is_file()
 ids=j(BC/'start.json')['sources'];shas={};read=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for i in ids:
   for k in 'UT':
    src=A/'models'/str(i)/(k+'.npz');th=BC/'models'/str(i)/(k+'_teacher.npz');old=V8/'feedback408'/f'{i}_{k}.npz'
    with np.load(src) as d,np.load(th) as f,np.load(old) as v:
     data={key:d[key] for key in ('ids','R','X','Y','w')};buf=io.BytesIO();np.savez_compressed(buf,**data,residual=f['w'],warm=v['warm']);z.writestr(f'{i}_{k}.npz',buf.getvalue());shas[f'{i}_{k}']=[read(src),read(th),read(old)]
  for f in [V7/'learner407.py']+[P/n for n in ('history409.py','inquiry409.py','stable409.py','agent409.py','PROTOCOL.md','MODEL.md','ROTATION.md','DOSE.md','OPEN_QUESTION.md','CORRECTION.md','USE.md')]:z.write(f,f.name)
  # Export precisely the simulator-free class used by the open-domain native runner, without its simulator imports.
  src=(P/'open409.py').read_text(encoding='utf8');node=next(x for x in ast.parse(src).body if isinstance(x,ast.ClassDef) and x.name=='OpenInquiry')
  z.writestr('open_policy409.py','import numpy as np\nfrom inquiry409 import features\nfrom learner407 import design\nfrom history409 import symbol\n'+ast.get_source_segment(src,node)+'\n')
  z.writestr('sources.json',json.dumps(dict(models=shas,definition=[read(P/'open409.py'),read(P/'inquiry409.py'),read(P/'stable409.py')],studies=[f.name for f in [A,BC,O,C] if f]),indent=1))
 counts={}
 with tempfile.TemporaryDirectory() as temp:
  with zipfile.ZipFile(out) as z:z.extractall(temp)
  sys.path.insert(0,temp);import agent409;assert Path(agent409.__file__).resolve().parent==Path(temp).resolve()
  groups=[(BC,'learned','learned'),(O,'open_value','open_value')]+([(C,'stable_open','open_value'),(C,'stable_six','six_value')] if C else [])
  for study,role,key in groups:
   n=0
   for i in ids:
    policies={k:agent409.Policy(temp,i,k) for k in 'UT'}
    for d in sorted((study/'capture'/str(i)).glob('*_blind')):
     tr={}
     with gzip.open(d/'native.jsonl.gz','rb') as f:
      for line in f:
       if b',"ordinary","episode",' in line:
        x=json.loads(line);tr[x[0],x[4]]=x[9]
     for k in 'UT':
      for r in j(d/(k+'_cases.json')):
       if 'opts' not in r:continue
       opts=r['all'] if study!=BC else r['opts'];t=policies[k].begin(tr[k,r['h']],r['g'],opts,role)
       qr=r['q'] if study!=BC else r['promise']['q'];assert t.q==qr[key]
       qobs=r['zero'] if study!=BC else r['probe'];a=t.after_probe(qobs['y'][str(t.q)]);assert a==r['nom'][key] and t.after_two_trials(r['one']['y'][str(a)],r['two']['y'][str(a)])==r['keep'][key];n+=1
   counts[role]=n
 obj=dict(verified_new_held_cases=counts,bytes=out.stat().st_size,sha256=read(out),new_simulator_episodes=0)
 with (out.with_suffix('.verification.json')).open('x',encoding='utf8') as f:json.dump(obj,f,indent=2)
 print(obj)
if __name__=='__main__':main()

