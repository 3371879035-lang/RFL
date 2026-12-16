from common414 import *
from zipfile import ZipFile,ZIP_DEFLATED
from infra410 import traces
import tempfile,subprocess
def run():
 model=H/'fit1'/'response_profiles.npz';assert read(model.parent/'exit.json')['model']==sha(model)
 out=H/'feedback414.zip'
 with ZipFile(out,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
  for n in ('runtime414.py','features414.py','actor414.py','USE.md'):z.write(H/n,n)
  z.write(model,model.name)
 dp=H/'blind1'/'capture'/'0'/'000_blind';ts=traces(dp);d=[]
 for k in 'UT':
  for r in read(dp/(k+'_cases.json')):
   if 'q' not in r:continue
   q=r['q'];a,b,l=r['A']['whole'],r['B']['whole'],r['lock']['whole'];ps=programs(r['opts'])
   code=lambda i:[r['opts'][j] for j in ps[i]] if i>=0 else []
   d.append([ts[k,r['h']],r['g'],r['opts'],q,r['first_test']['y'][str(q)],r['second']['y'][str(a)],r['third']['y'][str(b)],[code(a),code(b),code(l)]])
 with tempfile.TemporaryDirectory() as td:
  with ZipFile(out) as z:z.extractall(td)
  scr="""import json,sys
from runtime414 import Inquiry,Actor
m=Actor('response_profiles.npz');d=json.loads(sys.stdin.read())
for tr,g,op,q,o,y,u,expect in d:
 h=Inquiry(m,tr,g,op,q,o);assert [h.propose(),h.follow(y),h.finish(u)]==expect
print(len(d))"""
  r=subprocess.run([sys.executable,'-B','-c',scr],cwd=td,input=json.dumps(d),text=True,capture_output=True,check=True);assert int(r.stdout)==len(d)>0
 dump(H/'package.json',dict(sha=sha(out),bytes=out.stat().st_size,weight_hash=sha(model),actual_whole_decisions_replayed=len(d)))
if __name__=='__main__':run()

