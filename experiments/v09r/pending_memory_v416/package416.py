from pathlib import Path
import gzip,json,sys,hashlib,zipfile,tempfile,subprocess
from summarize416 import read,wr
P=Path(__file__).resolve().parent
def make(wire):
 ex=P/('wire_exam' if wire else 'exam1');fit=P/('wire_fit' if wire else 'fit1');m=read(fit/'exit.json');assert read(ex/'audit.json')['complete']
 weight=fit/f"epoch_{m['selected']}.npz";assert hashlib.sha256(weight.read_bytes()).hexdigest()==m['sha']
 target=P/('portable_wire.zip' if wire else 'feedback416.zip');res={}
 for f in sorted((ex/'capture').glob('*/window_*')):
  done=False;used=False
  with gzip.open(f/'chronology.jsonl.gz','rt',encoding='utf8') as src:
   for line in src:
    if not line.startswith('["m",'):continue
    _,tag,*v=json.loads(line)
    if tag=='grant' and v[0]==4 and v[2]=='learn' and not used:
     b,s,a,p,old,_=v;res=dict(block=b,slot=s,uid=p['uid'],side=p['side'],depth=p['depth'],before=old);used=True
    elif used and tag=='receipt' and v[1]==s and v[2]=='learn':
     res.update(paid_result=v[6],after=v[7],capture=f.relative_to(ex).as_posix());done=True;break
  if done:break
 assert done
 with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for nm in ('actor416.py','card416.py','scheduler416.py','make_public416.py','PACKAGE.md','replay_example.py'):z.write(P/nm,nm)
  z.write(weight,'values.npz');z.write(f/'midpanel.json','case_memory.json');z.writestr('receipt_example.json',json.dumps(res))
 with tempfile.TemporaryDirectory() as td:
  with zipfile.ZipFile(target) as z:z.extractall(td)
  r=subprocess.run([sys.executable,'-B',str(Path(td)/'replay_example.py')],cwd=td,check=True,capture_output=True,text=True)
 p=dict(portable=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),selected=weight.name,checkpoint_sha=m['sha'],independent_directory_demo=r.stdout.strip(),source=res['capture']);wr(ex/'portable_check.json',p);print(p)
if __name__=='__main__':make(len(sys.argv)>1 and sys.argv[1]=='wire')

