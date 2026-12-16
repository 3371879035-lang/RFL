from pathlib import Path
import sys,hashlib,json
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
here=Path.cwd()
base=here.parent.parent
old=here.parent/'evidence_state_spatial_rfl_v543'
if __name__=='__main__':
 for n,h in [(543,'a190fbad06bf03305db2a3870ea135bdee3fb1b3f3c8f867f7c5f5a0585b7ef3'),(534,None)]:
  d=next(here.parent.glob('*v'+str(n)))
  f=d/'SHA256SUMS.txt'
  if h:assert sha(f)==h
  assert all(sha(d/k)==v for v,k in (line.split('  ',1) for line in f.read_text().splitlines()))
  print(n,sha(d/'RESULTS.json'),flush=True)
 result={p.relative_to(base).as_posix():sha(p) for p in base.rglob('*') if here not in p.parents and p.is_file()}
 if sys.argv[1]=='after':assert result==json.load(open('before.json'))
 with open(sys.argv[1]+'.json','x') as f:json.dump(result,f,sort_keys=True,indent=1)
 print(len(result),sha(Path(sys.argv[1]+'.json')))
