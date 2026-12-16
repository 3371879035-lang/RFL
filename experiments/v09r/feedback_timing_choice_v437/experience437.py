from world437 import *
from concurrent.futures import ProcessPoolExecutor
def save(i,src,rows):
 out=HOME/'experience';ids,xx,pan=zip(*rows);v={'id':np.array(ids,'i8'),'x':np.array(xx,'f4')}
 for j,k in enumerate(('m','wait','waitcost','branch','cost')):v[k]=np.array([[y[j] for y in case] for case in pan],'u1')
 p=out/f'{src}_{i}.npz';np.savez_compressed(p,**v);return dict(source=src,i=i,rows=len(rows),sha=dig(p))
def archived(i,v):
 p=P/'field' if v==436 else old.PRE/'field';f=p/(f'run_{i}.jsonl.gz' if v==436 else f'chronology_{i}.jsonl.gz');assert dig(f)==rd(p/f'exit_{i}.json')['sha'];rows=[]
 with gzip.open(f,'rb') as fp:
  for line in fp:
   if line.startswith((b'["scene_and_ties"',b'["failure_and_two_ties"')):
    q=json.loads(line)[1]['meta'];rules=q.get('r',q.get('rules'));panel=[]
   elif line.startswith((b'["independent"',b'["independent_check"')) and len(panel)<32:
    o=json.loads(line)[1];raw,z,c=(o['raw'],o['z'],o['c']) if v==435 else o;assert raw['t']==(24 if v==435 else 40)+len(panel);panel.append(panel_one(raw,rules,z,c))
   elif line.startswith((b'["end"',b'["end_case"')):
    assert len(panel)==32;rows.append((q['root'],q['x'],panel))
 result=save(i,str(v),rows);result['input']=dig(f);return result
def worker(i):
 o=HOME/'experience';t=time.monotonic();past=[archived(i,435),archived(i,436)];cts=Counter();rows=[]
 with gzip.open(o/f'witness_{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fp:
  for q,j in cases(i,'practice',o,cts):
   panel=[]
   for s in range(24,56):
    z,c=j.factorial(s);raw=j.raw(s);panel.append(panel_one(raw,q['r'],z,c))
    if s==24:fp.write(enc([q,raw,z,c])+'\n')
   rows.append((q['root'],q['x'],panel))
 z=save(i,'fresh',rows);z['counts']=cts;res=dict(parts=past+[z],wall=time.monotonic()-t);wr(o/f'exit_{i}.json',res);return res
if __name__=='__main__':
 o=HOME/'experience';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),protocol=dig(HOME/'PROTOCOL.md'),math=dig(HOME/'MATH.md'),src=[dig(HOME/s) for s in ('world437.py','experience437.py')],seed=SEED,starts=START))
 with ProcessPoolExecutor(8) as pool:r=list(pool.map(worker,range(8)))
 wr(o/'done.json',dict(complete=True,workers=r,utc=time.time()));print([[v['rows'] for v in d['parts']] for d in r],flush=True)

