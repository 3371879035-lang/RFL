"""Reuse only real, already paid V400 PRACTICE rollouts. Do not touch its trial or blind data."""
from pathlib import Path
import sys,json,gzip
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).resolve().parent;OLD=P.parent/'situated_feedback_v400';sys.path.insert(0,str(OLD))
from policy400 import prep,state,design,Trained,LIVE
def j(p):return json.loads(p.read_bytes())
def put(p,d):
 with p.open('x',encoding='utf8') as f:json.dump(d,f,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist())
def feat(x,e,t,o,req,did,initial,model):
 zz=design(x,e,t,state(o,did[-1],did[4],req[-1],initial),np.zeros(LIVE,'f'),1);raw=model.late(zz);return np.r_[zz[:131],raw].astype('f')
def utility(ref,y,g):return -1 if ref&~y else int(bool(y&~ref&g))
def one(i):
 root=OLD/'run2';ex=j(root/'exit.json');assert ex['complete'];home=root/str(i);model={k:Trained.load(root/'portable'/str(i)/k,'live').model for k in 'UT'};records={k:[] for k in model};info={}
 for w in range(ex['waves']):
  d=home/f'{w:03}_practice';ev={k:j(d/(k+'_evidence.json'))['training']['tree'] for k in model};div={k:j(d/(k+'_division.json')) for k in model};paths={};ref={}
  with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    if not l.startswith(('["finish","U","investigate"','["finish","T","investigate"','["finish","U","ordinary_visible_then_choose"','["finish","T","ordinary_visible_then_choose"')):continue
    o=json.loads(l);k=o[1]
    if o[4]==ev[k]['h'] and o[7][0]=='fixed':paths[k,o[3]]=o
  with gzip.open(d/'references.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    if not l.startswith('["finished",'):continue
    o=json.loads(l);k=o[2]
    if o[1]==ev[k]['ref']:assert o[4]==ev[k]['root'];ref[k]=o[7]
  with np.load(d/'public_before.npz') as Z:
   for k,tr0 in ev.items():
    h=tr0['h'];g=div[k]['g'][h];b=int(tr0['b']);x=prep(Z[k+'_x'][h],b,g,div[k]['legal'][h]);rt=tr0['root']
    for es,arm in tr0['arms'].items():
     e=int(es);orig=paths[k,arm['only']];tr,sub=orig[9:11];did=[v[2] for v in tr];base=orig[8]
     for t in range(5,len(tr)):
      yy=[];lag=[]
      for rid in arm['by_time'][str(t)]:
       o=paths[k,rid];assert o[9][:t]==tr[:t] and o[9][t][:2]==tr[t][:2];ff=next((j-t for j,(v,other) in enumerate(zip(tr,o[9])) if v[2]!=other[2]),-1);assert ff>=0 or (o[9]==tr and o[8]==base);yy.append(o[8]);lag.append(ff)
      F=feat(x,e,t,tr[t][0]+[tr[t][1]],sub[:t],did[:t],tr[4][0],model[k]);records[k].append((F,yy,lag,[w,rt,b,e,g,t,tr[t][1],ref[k],base],arm['by_time'][str(t)]))
 for k,rows in records.items():
  F,Y,A,I,S=(np.array(z) for z in zip(*rows));assert np.all(Y[np.arange(len(Y)),I[:,6]]==I[:,8]);out=P/'archive'/f'{i}_{k}.npz'
  with out.open('xb') as f:np.savez_compressed(f,X=F.astype('f'),end=Y.astype('i1'),lag=A.astype('i1'),keys=I.astype('int64'),receipts=S.astype('int32'))
  info[k]=dict(frames=len(I),episodes=len({(v[0],v[1],v[3]) for v in I}),roots=len(set(I[:,1])),physical_branch_records=len(set(zip(np.repeat(I[:,0],4),S.flat))),waves=ex['waves'])
 return i,info
if __name__=='__main__':
 d=P/'archive';d.mkdir();info={}
 with ProcessPoolExecutor(max_workers=4) as pool:
  for i,v in pool.map(one,range(8)):info[i]=v;print(i,v,flush=True)
 put(d/'index.json',info)

