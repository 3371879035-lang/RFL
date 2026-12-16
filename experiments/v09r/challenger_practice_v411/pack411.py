from infra411 import *
from zipfile import ZipFile,ZIP_DEFLATED
def main():
 train,zipname=sys.argv[1:3];f=P/train/'freeze.npz';assert sha(f)==read(P/train/'exit.json')['frozen'];base=V10/'feedback410.zip'
 assert sha(base)=='118025bc4a85ac2e47e41f2a3e2a1c61736f49a1f9e72d6630fc93a1f01c16ad'
 with ZipFile(base) as src,ZipFile(P/zipname,'x',ZIP_DEFLATED,compresslevel=3) as z:
  keep=['agent409.py','learner407.py','inquiry409.py','history409.py','reader410.py']+[f'{i}_{k}{s}.npz' for i in range(8) for k in 'UT' for s in ('','_full')]
  import hashlib
  manifest={};note=lambda n,v:manifest.update({n:hashlib.sha256(v).hexdigest()})
  for n in keep:
   b=src.read(n);z.writestr(n,b);note(n,b)
  for n in ('actor411.py','decision411.py','policy411.py','commit411.py','MODEL.md','PROTOCOL.md','PRECOMMIT.md','USE.md','freeze.npz'):
   b=(f if n=='freeze.npz' else P/n).read_bytes();z.writestr(n,b);note(n,b)
  z.writestr('provenance.json',json.dumps(dict(inherited_zip=sha(base),weights=sha(f),files=manifest),sort_keys=True))
 print(sha(P/zipname))
if __name__=='__main__':main()
