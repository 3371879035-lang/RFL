from history_lock import *
from concurrent.futures import ThreadPoolExecutor
import os,time
def paths(path):
 with os.scandir(path) as it:
  for f in it:
   if f.is_dir():
    if f.path!=str(here):yield from paths(f.path)
   elif f.is_file():yield f.path
def process(chunk):
 out=[]
 for p in chunk:
  with open(p,'rb') as f:
   v=hashlib.sha256(f.read()).hexdigest() if os.fstat(f.fileno()).st_size<1048576 else hashlib.file_digest(f,'sha256').hexdigest()
  out.append(v+'  '+p[len(str(base))+1:].replace(chr(92),'/')+'\n')
 return out
if __name__=='__main__':
 phase=sys.argv[1]
 dest=Path(phase+'.sha256')
 items=sorted(paths(str(base)))
 print(len(items),flush=True)
 with ThreadPoolExecutor(max_workers=12) as pool,dest.open('x',encoding='utf8',newline='\n') as file:
  for n,out in enumerate(pool.map(process,[items[i:i+64] for i in range(0,len(items),64)])):
   file.writelines(out)
   if n%500==0:print(time.strftime('%H:%M:%S'),n*64,flush=True)
 print(sha(dest))
 if phase=='after':assert sha(dest)==sha(Path('before.sha256'))
