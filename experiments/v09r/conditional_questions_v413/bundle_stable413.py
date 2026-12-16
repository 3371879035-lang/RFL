from common413 import *
from zipfile import ZipFile,ZIP_DEFLATED
import io,tempfile,subprocess
def go():
 path=P/'feedback413_stable.zip';src=(P/'opportunity_cost_b'/'bcost.py').read_text(encoding='utf8');pure='from actor413 import info,five\n\n'+'def plan('+src.split('def plan(',1)[1]
 with ZipFile(path,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
  for dest,f in [('actor413.py',P/'actor413_stable.py'),('public413.py',P/'public413.py'),('actor.npz',P/'fit1'/'actor.npz'),('USE.md',P/'USE.md'),('NUMERICS.md',P/'NUMERICS.md')]:z.write(f,dest)
  z.writestr('opportunity413.py',pure);z.writestr('COST.md','For the V413b research comparison, call opportunity413.plan(probes,target,original_third,draw,probe_defaults). indices["net"] = -1 means keep the default current trials and transmit no cross-task receipt. Otherwise pay for that probe. Even when a future target proposal changes, it is only a request to try the whole action on that target; it cannot write by itself.')
 with tempfile.TemporaryDirectory() as t:
  with ZipFile(path) as z:z.extractall(t)
  # Inputs/outputs from an actual held-matched block. They are not written to the distribution.
  dp=next((P/'blind1'/'capture'/'0').glob('*_blind'));cases=read(dp/'U_cases.json');B=read(dp/'U_blocks.json')[0];ts=traces(dp);inp=[]
  for n,j in [*B['offers'],B['target']]:
   r=cases[n];q,s=r['q'],r['s'];inp.append([n,j,r['b0'],ts['U',r['h']],r['g'],r['opts'],q,s,r['first_test']['y'][str(q)],r['second_test']['y'][str(s)]])
  textin=json.dumps(inp);code="""import json,sys
from public413 import encode
from actor413 import Actor
from opportunity413 import plan
rows=json.loads(sys.stdin.read());m=Actor('actor.npz')
pred=[(n,j,*m.predict(*encode(tr,g,opts,q,s,o,v))) for n,j,b,tr,g,opts,q,s,o,v in rows]
print(json.dumps(plan(pred[:-1],pred[-1],rows[-1][2],0,[v[2] for v in rows[:-1]])))"""
  r=subprocess.run([sys.executable,'-B','-c',code],cwd=t,text=True,input=textin,capture_output=True,check=True)
  p=json.loads(r.stdout);assert p['indices']['active']==B['plan']['indices']['active'] and abs(p['dg']-B['plan']['dg'])<1e-8 and abs(p['dc']-B['plan']['dc'])<1e-8
 dump(P/'bundle_stable.json',dict(sha256=sha(path),bytes=path.stat().st_size,frozen_weights=sha(P/'fit1'/'actor.npz'),standalone_probe_checked=True))
if __name__=='__main__':go()

