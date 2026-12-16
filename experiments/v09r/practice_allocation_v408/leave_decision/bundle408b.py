"""Build an isolated module + weights distribution, then replay decisions using the extracted artifact itself."""
from pathlib import Path
import os,sys,tempfile,zipfile,json,gzip,hashlib,io
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
P=Path(__file__).resolve().parent;V8=P.parent
def j(path):return json.loads(path.read_bytes())
def main():
 out=P/sys.argv[1];dst=P/sys.argv[2];src=V8/'feedback408.zip';audit=j(out/'audited.json')
 with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as f,zipfile.ZipFile(src,'r') as old:
  for n in old.namelist():
   # Report the parent artifact's verification under an unambiguous name.
   f.writestr('parent_verified.json' if n=='verified.json' else n,old.read(n))
  for i in j(out/'start.json')['sources']:
   for k in 'UT':
    with np.load(out/'models'/str(i)/(k+'.npz'),allow_pickle=False) as w:
     buf=io.BytesIO();np.savez_compressed(buf,w=w['w'],mean=w['mean']);f.writestr(f'{i}_{k}_leave.npz',buf.getvalue())
  for p in ('policy408b.py','leave408.py','USE_408B.md','PROTOCOL.md'):f.write(P/p,'PROTOCOL_408B.md' if p=='PROTOCOL.md' else p)
  f.writestr('source408b.json',json.dumps(dict(parent_zip_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),frozen=j(out/'start.json')['sha'],training=audit['training'],domain='thermal simulator: 8 sources, U/T'),indent=1))
 n=0;waves=0
 with tempfile.TemporaryDirectory() as tmp:
  t=Path(tmp)
  with zipfile.ZipFile(dst) as f:f.extractall(t)
  sys.path.insert(0,tmp)
  import policy408b
  assert Path(policy408b.__file__).resolve().parent==t.resolve()
  for i in j(out/'start.json')['sources']:
   for k in 'UT':
    pol=policy408b.Policy(t,i,k)
    for d in sorted((out/'capture'/str(i)).glob('*_blind')):
     W=pol.prepare(j(d/'cards.json')[k]);raw={}
     with gzip.open(d/'native.jsonl.gz','rb') as fh:
      for l in fh:
       if b',"first","episode",' in l:
        v=json.loads(l)
        if v[0]==k:raw[v[4]]=v[9]
     waves+=1
     for r in j(d/(k+'_cases.json')):
      if 'q' not in r:continue
      sess=pol.begin_failure(W,raw[r['h']],r['g'],r['opts']);assert sess.q==r['q']
      a=sess.after_diagnostic(r['o0']);assert a==r['a'];b=sess.after_first_whole(r['o1'][str(a)]);assert b==r['b']
      choices,adv=pol.after_trials(sess,r['g'],r['o2'][str(b)])
      assert all(choices[z]==r['keep'][z] for z in ('model','empirical','constant','situated')) and abs(adv-r['adv'])<2e-10;n+=1
 assert n==audit['counts']['eligible'];e=dict(new_held_failures=n,decision_methods=4,replayed_leave_choices=4*n,wave_tracks=waves,extra_simulations=0,zip=dst.name,bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
 with (out/'export_verified.json').open('x',encoding='utf8') as f:json.dump(e,f,indent=2)
 print(e)
if __name__=='__main__':main()

