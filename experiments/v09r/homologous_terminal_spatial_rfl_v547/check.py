from pathlib import Path
import hashlib,json,sys
def old(n):return next(Path('..').glob('*v'+str(n)))
def check():
 D={str(n)+'/'+f:hashlib.sha256((old(n)/f).read_bytes()).hexdigest() for n in (534,546) for f in ('RESULTS.json','SHA256SUMS.txt')}
 assert D['546/RESULTS.json'].startswith('aceac3f8') and D['534/RESULTS.json'].startswith('5043a296')
 if Path('before.json').exists():assert D==json.loads(Path('before.json').read_bytes())
 return D
if __name__=='__main__':
 d=check();print(d);Path(sys.argv[1]+'.json').open('x').write(json.dumps(d,indent=1))
