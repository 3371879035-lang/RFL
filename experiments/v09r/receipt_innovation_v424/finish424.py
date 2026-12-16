from pathlib import Path
import json,gzip,zipfile,tempfile,subprocess,sys,hashlib
d=Path(__file__).resolve().parent;o=d/'dispute1';load=lambda p:json.loads(p.read_text(encoding='utf8'));raw=load(o/'result.json');m=load(d/'dispute_fit'/'model.json');cases=[]
for w in raw['workers']:
 f=o/f"{w['i']}.json.gz";assert hashlib.sha256(f.read_bytes()).hexdigest()==w['sha']
 for r in json.load(gzip.open(f,'rt',encoding='utf8')):
  d0,d1,r0=r['evidence'];a=r['kept'];cases.append(dict(first=[r['q'],a['full'],a['eight'],d1,d0],second=r['repeat'],unread=a['masked'],decision=a['resolve']))
f=d/'dispute_reader424b.zip'
with zipfile.ZipFile(f,'x',compression=zipfile.ZIP_DEFLATED) as z:
 z.write(d/'resolve_receipt.py','resolve_receipt.py');z.writestr('weights.json',json.dumps({'lambda':m['lambda_history']['value'],'gamma':m['gamma_actual']['value']}));z.writestr('visible_cases.json',json.dumps(cases));z.writestr('README.txt','This is the two-scalar add-on to feedback424, not an end-to-end game agent. Extract and run python -B resolve_receipt.py. No held futures are supplied.')
with tempfile.TemporaryDirectory() as td:
 with zipfile.ZipFile(f) as z:z.extractall(td)
 a=subprocess.run([sys.executable,'-B','resolve_receipt.py'],cwd=td,text=True,capture_output=True,check=True);out=dict(complete=True,bytes=f.stat().st_size,sha=hashlib.sha256(f.read_bytes()).hexdigest(),replayed=len(cases),message=a.stdout.strip())
(o/'portable.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(out)
