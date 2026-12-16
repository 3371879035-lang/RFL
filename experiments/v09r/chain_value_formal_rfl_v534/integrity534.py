"""Additional independent integrity check on development correction and historical snapshots."""
from pathlib import Path
import hashlib,json
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p):
 for f,h in read(p)['files'].items():assert sha(p.parent/f)==h,f
def main():
 d=Path('dev');f=Path('formal');old=Path('../unified_revision_formal_rfl_v533')
 ref={p.relative_to(old).as_posix():sha(p) for p in old.rglob('*') if p.is_file()}
 assert len(ref)==659 and ref['SHA256SUMS.txt']=='8df18ed7bab15f6036796d941c46b4c40d13bcfdd37bf971b12d08d69a46e18f'
 assert all(ref[s]==h for h,s in (line.split('  ',1) for line in (old/'SHA256SUMS.txt').read_text().splitlines()))
 assert ref==read('before533.json')
 if Path('after533.json').exists():assert ref==read('after533.json')
 else:Path('after533.json').open('x').write(json.dumps(ref,sort_keys=True,indent=1))
 check(d/'correction.lock');check(d/'corrected.finish')
 check(f/'formal.lock')
 assert sha(f/'formal.lock')=='40a55fdef9b537a24a4157bfc9ac5170462994b83a3277553938952ecaaa20c6'
 assert sha(f/'power534.py')==sha(d/'power534.py')
 for i in (1,2,3):
  p=d/('rep'+str(i))
  assert (p/'fixed_train.py').read_bytes()==(p/'train534.py').read_bytes().replace(b'cases=raw("L.data")',b'cases=__import__("plant534").raw("L.data")')
  assert (p/'fixed_parallel.py').read_bytes()==(p/'parallel534.py').read_bytes().replace(b'train534.py',b'fixed_train.py')
  assert (p/'fixed_train.py').read_bytes()==(f/'train534.py').read_bytes()
  assert read(d/'correction.lock')['time']<(p/'training2.json').stat().st_mtime
 assert read(d/'corrected.finish')['time']<read(d/'post.lock')['time']
 for x in [d,f]:
  for name in ('training.done','lockE.json','C.seal','C.finish','post.lock','trial.finish','trial.seal'):
   check(x/name)
  assert read(x/'C.open')['seal']==sha(x/'C.seal')
  assert read(x/'C.seal')['time']<=read(x/'C.open')['time']<read(x/'C.finish')['time']
 assert sha('RESULTS.json')==sha(f/'RESULTS.json')
 if Path('SHA256SUMS.txt').exists():
  m={s:h for h,s in (line.split('  ',1) for line in Path('SHA256SUMS.txt').read_text(encoding='utf8').splitlines())}
  assert m=={p.as_posix():sha(p) for p in Path('.').rglob('*') if p.is_file() and p.as_posix()!='SHA256SUMS.txt'}
  print('manifest',len(m),sha('SHA256SUMS.txt'))
 print('v533 identical',len(ref),'correction verified',read('RESULTS.json')['decision'],sha('RESULTS.json'))
if __name__=='__main__':main()
