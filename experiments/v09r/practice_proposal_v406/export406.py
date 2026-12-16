"""Export the proposal heads and replay the actual signed proposals using only exported code/weights + public failed traces."""
from pathlib import Path
import zipfile,sys,tempfile,hashlib,subprocess,json
P=Path(__file__).resolve().parent
CHECK = """import sys,json,gzip,pickle
from pathlib import Path
wd,base=map(Path,sys.argv[1:3]);sys.path.insert(0,str(wd));import propose406
assert Path(propose406.__file__).resolve().parent==wd.resolve()
C={}
for run,target in [('full1',False),('target1',True)]:
 count=0
 for sd in sorted((base/run/'capture').glob('[0-7]')):
  i=int(sd.name)
  first=pickle.load((wd/str(i)/'first_probe.pkl').open('rb'));heads=pickle.load((wd/str(i)/'matched_targets.pkl').open('rb'))
  for d in sd.glob('*_blind'):
   with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
    e={(v[0],v[3]):dict(tr=v[9],sub=v[10]) for v in map(json.loads,f) if v[2]=='episode'}
   for k in 'UT':
    roles=({'old':(first[k],1),'same':(heads[k]['same'],1),'next':(heads[k]['next'],1)} if target else {'local':(first[k],1),'history':(first[k],0)})
    for v in json.loads((d/(k+'_cases.json')).read_bytes()):
     if not v['failed']:continue
     b=e[k,v['first'][0]];o=propose406.options(b,v['legal'])
     for n,(weights,flag) in roles.items():
      choice,p=weights.choose(b['tr'],v['g'],o,flag)
      assert list(choice)==v['variants'][n][1:] and abs(p-v['predictions'][n])<1e-10
      count+=1
 C[run]=count
print(json.dumps(C))"""
def main():
 zname=P/'proposal_heads_v406.zip'
 with zipfile.ZipFile(zname,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for f in ('USAGE.md','propose406.py','PROBE.md','NEXT_TARGET.md'):z.write(P/f,f)
  for i in range(8):
   z.write(P/'full1'/str(i)/'proposals.pkl',f'{i}/first_probe.pkl');z.write(P/'target1'/str(i)/'heads.pkl',f'{i}/matched_targets.pkl')
 with tempfile.TemporaryDirectory() as d:
  with zipfile.ZipFile(zname) as z:assert z.testzip() is None;z.extractall(d)
  res=subprocess.run([sys.executable,'-I','-B','-c',CHECK,d,str(P)],check=True,stdout=subprocess.PIPE,text=True)
 R=dict(verified_predictions=json.loads(res.stdout),filesize=zname.stat().st_size,sha256=hashlib.sha256(zname.read_bytes()).hexdigest());(P/'export_result.json').write_text(json.dumps(R),encoding='utf8');print(R)
if __name__=='__main__':main()

