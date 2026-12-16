"""Only V398B ordinary practice and practice recipients. Reconstruct every outcome from the actual intervention path, not from an inferred optimum."""
from pathlib import Path
import json,gzip,numpy as np,hashlib
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent;LAST=P.parent/'revisable_explanations_v398'
def j(p):return json.loads(p.read_bytes())
def write(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda v:v.tolist())
def signature(tr):
 return (int(tr[5][2]) if len(tr)>5 else -3,tuple(tr[6][0]+[tr[6][1]]) if len(tr)>6 else ())
def classes(obs):
 distinct=[];out=[]
 for o in obs:
  if o not in distinct:distinct.append(o)
  out.append(distinct.index(o))
 return out
def source(i):
 src=LAST/'program1'/str(i);out=P/'warm';K=['U','T'];rows={k:[] for k in K}
 for hh in range(14):
  d=src/f'{hh:03}_practice';Z={k:dict(np.load(d/(k+'_original_early.npz'))) for k in K}
  if hh<4:rr=j(d/'ordinary_randomized_programs.json');records={k:[(s['h'],s['x'],s) for s in rr[k]] for k in K}
  else:
   rr=j(d/'complete_third_grading_and_label.json');nn=j(d/'third_actual_receipt_and_submissions.json');records={k:[(s['t'],n['x'],s) for s,n in zip(rr[k],nn[k])] for k in K}
  paths={};obs={};refs={}
  with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    a=json.loads(l)
    if a[0]=='receipt':obs[a[1],a[2]]=a[4]
    elif a[0]=='finish':paths[a[2],a[1]]=(a[3],a[4],a[6],a[5],*signature(a[7]))
  with gzip.open(d/'references.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    a=json.loads(l)
    if a[0]=='finished':refs[a[2],a[1]]=(a[3],a[4],a[7])
  for k in K:
   for h,x,s in records[k]:
    rt=int(Z[k]['root'][h]);ob=obs[k,h];n=ob['nat']
    if n<0:continue
    bb=s['B'];assert refs[k,bb['id']]==(h,rt,bb['bit']);sel=[paths[k,s['actual'][str(a)]['id']] for a in range(4)];assert all(q[:4]==(h,rt,s['actual'][str(a)]['bit'],a) for a,q in enumerate(sel));assert s['actual'][str(n)]['id']==s['actual']['4']['id']
    rows[k].append((rt,x,n,bb['bit'],[q[2] for q in sel],[q[4] for q in sel],classes([q[5] for q in sel])))
 n={}
 for k,rs in rows.items():
  rt,x,nat,bb,z,ex,oo=map(np.asarray,zip(*rs));assert len(np.unique(rt))==len(rs);np.savez_compressed(out/f'{i}{k}.npz',rt=rt,x=x.astype('f'),nat=nat,B=bb,z=z,did=ex,nxt=oo);n[k]=len(rs)
 return i,n
if __name__=='__main__':
 (P/'warm').mkdir()
 with ProcessPoolExecutor(max_workers=4) as pool:o=dict(pool.map(source,range(8)))
 write(P/'warm/records.json',o);print(o)

