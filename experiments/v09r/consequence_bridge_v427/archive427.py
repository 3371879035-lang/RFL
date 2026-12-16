"""Read only terminal signals from completed genuine training trials. No new environment calls."""
from pathlib import Path
import os,sys,gzip,json,time
P27=Path(__file__).resolve().parent
sys.path.insert(0,str(P27.parent/'prospective_tie_feedback_v426'))
from source426 import *
from audit407 import uc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
def paircode(base,end,net):return (int(net)+2)*16+int(base)*4+int(end)
def splitutility(b,ref,end,g):
 # Two disjoint contributions to the actual old utility, not a substitute reward.
 goal=lambda x:int(not(ref&~x) and bool(x&~ref&g))
 lost=lambda x:int(bool(ref&~x))
 return goal(end)-goal(b),lost(end)-lost(b)
def part(arg):
 nm,i=arg;src=(P22 if nm=='bank' else P23)/'practice1';p=src/f'data_{i}.npz'
 with np.load(p) as zz:z={s:zz[s] for s in ('id','track','window','first','Y')}
 ix=0;outs=[];ng=Counter()
 for folder in sorted((src/'capture'/str(i)).glob('window_*')):
  _,wi,k=folder.name.split('_');w=int(wi);record=read(folder/'records.json');rr={}
  with gzip.open(folder/'chronology.jsonl.gz','rb') as fh:
   for line in fh:
    if b'"label19"' not in line or not any(tag in line[:96] for tag in (b'"episode"',b'"ref"',b'"edit"',b'"whole"')):continue
    ty,wave,a=json.loads(line)
    if a[1]!='label19' or a[2] not in ('episode','edit','ref','whole'):continue
    kind=a[2];bit=a[8] if kind=='episode' else a[6][7] if kind=='ref' else a[11] if kind=='edit' else a[9]
    rr[int(wave),a[3]]=int(bit)
  for u in record['study']:
   r=record['rows'][u];wa=int(u.split(':')[0]);g=r['g'];tars=targets(r);s=int(z['first'][ix]);assert r['rt']==z['id'][ix] and z['window'][ix]==w and z['track'][ix]==int(k=='T') and g in (1,2)
   pairs=[];gef=[]
   for it,(bb,rf,targetsids) in enumerate(r['future19']):
    b=rr[wa,bb];ref=rr[wa,rf];zr=[];gr=[]
    for j in (s,1-s):
     end=rr[wa,targetsids[str(tars[j])]];a,c=splitutility(b,ref,end,g);net=uc(end,ref,g)-uc(b,ref,g);assert a-c==net==z['Y'][ix,it,j];zr.append(paircode(b,end,net));gr.append([a,c])
    pairs.append(zr);gef.append(gr)
   outs.append((r['rt'],g,pairs,gef));ix+=1;ng[g]+=1
 assert ix==len(z['id'])
 o=P27/'fit'/f'{nm}_{i}.npz'
 np.savez_compressed(o,ids=np.array([v[0] for v in outs],dtype=np.int64),goal=np.array([v[1] for v in outs],dtype=np.uint8),Z=np.array([v[2] for v in outs],dtype=np.uint8),comp=np.array([v[3] for v in outs],dtype=np.int8))
 return dict(archive=nm,i=i,n=ix,goals=dict(ng),sha=sha(o),original_data=sha(p))
if __name__=='__main__':
 o=P27/'fit';o.mkdir(exist_ok=True);assert not list(o.iterdir());tm=time.monotonic();jobs=[(s,i) for s in ('bank','cal') for i in range(8)]
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(part,jobs))
 dump(o/'archives.json',dict(complete=True,workers=rs,seconds=time.monotonic()-tm,program=sha(P27/'archive427.py')));print([(r['archive'],r['i'],r['n']) for r in rs],flush=True)
