"""Joint replay of both frozen numeric audits. No simulator/controller imports."""
import os,sys,subprocess,hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent.parent
def read(p):return json.loads((D/p).read_bytes())
def sha(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
def verify(p):
 lock=read(p)
 assert all(sha(k)==v for k,v in lock['files'].items())
def audit(folder,script):
 r=subprocess.run([sys.executable,'-B','-u',script],cwd=D/folder,check=True,stdout=subprocess.PIPE,text=True)
 print(r.stdout.strip(),flush=True);return r.stdout
if __name__=='__main__':
 verify('audit.lock')
 assert read('audit.lock')['time']<read('pilot.open')['time']
 assert sha('PROTOCOL.md')==sha('dev/PROTOCOL.md')
 assert 'VERIFIED ADVANCE '+sha('pilot.json') in audit('.','audit530.py')
 prev=read('before529.json')
 assert prev['SHA256SUMS.txt']=='7d5f272319df8c9945c7435b19a4c3cce6c97a8a7a73d35538770144d63ec3ed'
 assert read('dev/tick.lock')['time']<read('dev/T.seal')['time']
 r=audit('dev','auditTick530.py')
 decision=read('dev/RESULTS.json')['decision']
 assert 'VERIFIED '+decision+' '+sha('dev/RESULTS.json') in r
 assert decision=='STOP_T' and not any((D/'dev'/f).exists() for f in ('A.open','B.open','C.open','power.json'))
 dest=D/'RESULTS.json'
 if not dest.exists():dest.open('xb').write((D/'dev/RESULTS.json').read_bytes())
 assert sha('RESULTS.json')==sha('dev/RESULTS.json')
 print('VERIFIED',decision,sha('RESULTS.json'))
