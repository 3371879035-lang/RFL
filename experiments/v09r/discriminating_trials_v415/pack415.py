from shared415 import *
import zipfile,tempfile
def collect_examples():
 from raw414 import load
 examples=[]
 for dp in sorted((ROOT/'blind1'/'capture').glob('*/*_blind')):
  R,_,_=load(dp)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    tr=R[k,r['first'][0]][0][9];A=r['A']['read'];B=r['B']['read'];K=r['lock']['read'];ps=programs(r['opts']);f=lambda j:[r['opts'][s] for s in ps[j]] if j>=0 else []
    examples.append(dict(tr=tr,g=r['g'],opts=r['opts'],q=r['q'],first=r['first_test']['y'][str(r['q'])],a=f(A),pre=f(r['F']['long']['pre']),rival=f(r['F']['long']['other']),o1=r['second']['y'][str(A)],b=f(B),o2=r['third']['y'][str(B)],kept=f(K)))
    if len(examples)==64:return examples
 return examples
if __name__=='__main__':
 import subprocess
 assert read(ROOT/'blind1'/'audit.json')['complete']
 pkg=ROOT/'feedback415.zip';fit=ROOT/'fit1';assert sha(fit/'long.npz')==read(fit/'long.json')['sha']
 with zipfile.ZipFile(pkg,'x',zipfile.ZIP_DEFLATED) as fp:
  for path in (ROOT/'USE.md',ROOT/'MODEL.md',ROOT/'actor415.py',ROOT/'runtime415.py',OLD/'features414.py',fit/'long.npz'):fp.write(path,path.name)
 ex=collect_examples()
 with tempfile.TemporaryDirectory() as d:
  with zipfile.ZipFile(pkg) as fp:fp.extractall(d)
  d=Path(d);(d/'examples.json').write_text(json.dumps(ex),encoding='utf8')
  code="""import json
from runtime415 import Inquiry
from actor415 import InquiryNet
net=InquiryNet('long.npz')
for e in json.load(open('examples.json')):
 case=Inquiry(net,e['tr'],e['g'],e['opts'],e['q'],e['first']);p=case.question()
 assert (p['trial'],p['precommitted'],p['alternative'])==(e['a'],e['pre'],e['rival'])
 assert case.after_actual_probe(e['o1'])==e['b'] and case.after_actual_followup(e['o2'])==e['kept']
"""
  subprocess.run([sys.executable,'-B','-c',code],cwd=d,check=True)
 dump(ROOT/'package.json',dict(sha=sha(pkg),bytes=pkg.stat().st_size,cases=len(ex),checkpoint=sha(fit/'long.npz')));print('portable exact',len(ex))

