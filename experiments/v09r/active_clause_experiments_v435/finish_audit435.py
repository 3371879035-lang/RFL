"""Resume only the aggregate write, after the eight completed verified outputs and a missing Path import at the last line."""
from env435 import HOME,rd,wr,digest
from pathlib import Path
from collections import Counter
import gzip,json,numpy as np
o=HOME/'field';rs=[];rt=set()
for ew in rd(o/'done.json')['workers']:
 i=ew['i'];p=o/f'verified_{i}.json.gz';raw=o/f'chronology_{i}.jsonl.gz';assert digest(raw)==ew['sha'];ct=Counter();ids=[]
 with gzip.open(p,'rb') as f:r=json.load(f)
 with gzip.open(raw,'rb') as f:
  for line in f:
   if line.startswith(b'["end_case"'):ids.append(json.loads(line)[1])
   elif line.startswith(b'["independent_check"'):
    v=json.loads(line)[1]['raw'];assert set(v['ctrl'])=={'0','1','2','3'};ct.update(episodes=5,steps=v['ref']['steps']+sum(len(a['tr']) for a in v['ctrl'].values()))
 assert ids==[a['root'] for a in r] and len(r)==ew['stats']['eligible'] and ct['episodes']==len(r)*32*5;rt.update(ids);rs.append(dict(i=i,n=len(r),sha=digest(p),held=ct,historical_first_and_ties=rd(HOME/'experience'/f'exit_{i}.json')['n']))
with np.load(HOME/'fit'/'ids.npz') as z:tr=set(z['train'].tolist());dv=set(z['dev'].tolist())
assert not tr&dv and not (tr|dv)&rt
wr(o/'audit.json',dict(complete=True,workers=rs,train_roots=len(tr),dev_roots=len(dv),field_roots=len(rt),overlap=0,worker_source=digest(HOME/'audit435_first.py'),first_exit_log=digest(HOME/'audit.log'),aggregation=digest(Path(__file__)),scope='All per-case raw checks and eight verified files completed in the first invocation. Final writer alone failed on missing Path import. This aggregation reads sealed outputs and raw chronology; no simulator or optimization replay.'))

