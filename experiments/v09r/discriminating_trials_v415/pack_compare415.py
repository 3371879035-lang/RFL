from shared415 import *
import tempfile,zipfile,subprocess
from raw414 import load
if __name__=='__main__':
 old=ROOT/'feedback415.zip';z=ROOT/'rfl415_comparison.zip';small=ROOT/'fit1'/'short.npz';assert sha(old)==read(ROOT/'package.json')['sha'] and sha(small)==read(ROOT/'fit1'/'short.json')['sha']
 with zipfile.ZipFile(old) as base,zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as out:
  for n in base.namelist():out.writestr(n,base.read(n))
  out.write(small,'short.npz');out.write(ROOT/'FINDINGS.md','FINDINGS.md');out.writestr('CHECKPOINTS.txt',"Both checkpoints implement exactly the same InquiryNet API. Use short.npz to load the fixed five-minute checkpoint or long.npz to load the fixed thirty-minute checkpoint. No task simulator is included. The Markdown report links to the workspace for the full raw data.")
 samples=[]
 for dp in sorted((ROOT/'blind1'/'capture').glob('*/*_blind')):
  R,_,_=load(dp)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    tr=R[k,r['first'][0]][0][9];ps=programs(r['opts']);fn=lambda j:[r['opts'][i] for i in ps[j]] if j>=0 else []
    a,b,K=r['A']['short'],r['B']['short'],r['lock']['short'];f0=r['F']['short'];samples.append([tr,r['g'],r['opts'],r['q'],r['first_test']['y'][str(r['q'])],fn(a),fn(f0['pre']),fn(f0['other']),r['second']['y'][str(a)],fn(b),r['third']['y'][str(b)],fn(K)])
    if len(samples)==64:break
   if len(samples)==64:break
  if len(samples)==64:break
 with tempfile.TemporaryDirectory() as td:
  d=Path(td)
  with zipfile.ZipFile(z) as fp:fp.extractall(td)
  assert sha(d/'long.npz')==read(ROOT/'package.json')['checkpoint']
  (d/'examples.json').write_text(json.dumps(samples),encoding='utf8')
  proc="""import json
from runtime415 import Inquiry
from actor415 import InquiryNet
m=InquiryNet('short.npz')
for t,g,x,q,oq,a,p,r,oa,b,ob,keep in json.load(open('examples.json')):
 z=Inquiry(m,t,g,x,q,oq);f=z.question()
 assert [f['trial'],f['precommitted'],f['alternative']]==[a,p,r] and z.after_actual_probe(oa)==b and z.after_actual_followup(ob)==keep
"""
  subprocess.run([sys.executable,'-B','-c',proc],cwd=td,check=True)
 dump(ROOT/'comparison_package.json',dict(sha=sha(z),bytes=z.stat().st_size,short=sha(small),long=read(ROOT/'package.json')['checkpoint'],short_replay=len(samples),long_replay_in_identical_base=read(ROOT/'package.json')['cases']));print('portable short exact',len(samples))

