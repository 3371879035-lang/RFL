from infra412 import *
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
def main():
 name,pack=sys.argv[1:3];fit=P/name;f=fit/'freeze.npz';base=OLD/'feedback411.zip';assert sha(f)==read(fit/'exit.json')['freeze'] and sha(base)=='1b199b59453bdef87ed793af1ef87d67e9cd80458052cdeb4722e844861fd4cb'
 with ZipFile(base) as src,ZipFile(P/pack,'x',ZIP_DEFLATED,compresslevel=3) as z:
  files={};old=json.loads(src.read('provenance.json'))['files']
  def add(n,b):z.writestr(n,b);files[n]=hashlib.sha256(b).hexdigest()
  for n in src.namelist():
   if n.endswith(('.npz','.py')):
    b=src.read(n);assert hashlib.sha256(b).hexdigest()==old[n];add(n,b)
  for n in ('actor412.py','memory412.py','USE.md','MODEL.md','PROTOCOL.md'):add(n,(P/n).read_bytes())
  add('recheck_weights.npz',f.read_bytes());z.writestr('weights_provenance.json',json.dumps(dict(v411=sha(base),v412=sha(f),files=files),sort_keys=True))
 print(sha(P/pack))
if __name__=='__main__':main()
