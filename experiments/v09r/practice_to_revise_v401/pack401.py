"""Local, self-contained NumPy inference package; leave all logs/checkpoints in place."""
from pathlib import Path
import zipfile,hashlib,json,shutil
P=Path(__file__).resolve().parent;z=P/'portable_feedback_v401.zip';d=P/'portable'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert (d/'replay.json').is_file() and (P/'RESULTS.md').is_file()
 with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as od:
  for f in sorted(d.rglob('*')):
   if f.is_file() and '__pycache__' not in f.parts:od.write(f,f.relative_to(d).as_posix())
  for n in ('USAGE.md','RESULTS.md','MODEL.md','PATH_MODEL.md','analysis401/by_source.csv','analysis401/whole_by_source.csv','analysis401/findings.json','path_result.json','kernel_result.json','signal_result.json','factor_result.json','factor_contract.json','contract.json','path_contract.json'):od.write(P/n,n)
 with zipfile.ZipFile(z) as src:assert src.testzip() is None;members=len(src.namelist())
 info=dict(file=z.name,bytes=z.stat().st_size,members=members,sha256=sha(z),checked_crc=True)
 with (P/'package.json').open('x',encoding='utf8') as f:json.dump(info,f)
 print(info)
if __name__=='__main__':main()
