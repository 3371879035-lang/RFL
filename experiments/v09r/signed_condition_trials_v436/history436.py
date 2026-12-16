from task436 import *
from concurrent.futures import ProcessPoolExecutor
def save(i,nm,rows):
 st=HOME/'history';ids,x,s,z,c,tie=zip(*rows);p=st/f'{nm}_{i}.npz';s=np.array(s,'f2');z=np.array(z,'u1');assert physically_valid(z,s);np.savez_compressed(p,id=np.array(ids,'i8'),x=np.array(x,'f4'),s=s,z=z,c=np.array(c,'u1'),tie=np.array(tie,bool));return dict(i=i,kind=nm,n=len(ids),sha=dig(p))
def get435(i):
 o=PRE/'field';p=o/f'chronology_{i}.jsonl.gz';assert dig(p)==rd(o/f'exit_{i}.json')['sha'];rows=[]
 with gzip.open(p,'rb') as f:
  for l in f:
   if l.startswith(b'["failure_and_two_ties"'):
    q=json.loads(l)[1]['meta'];S=[];Z=[];C=[]
   elif l.startswith(b'["independent_check"'):
    if len(S)==24:continue
    q0=json.loads(l)[1];t=q0['raw'];assert t['t']==24+len(S);S.append([ctx(t['ctrl'][str(a)],q['rules'],d) for d,(a,b) in enumerate(ED)]);Z.append(q0['z']);C.append(q0['c'])
   elif l.startswith(b'["end_case"'):
    assert len(S)==24;rows.append((q['root'],q['x'],S,Z,C,True))
 out=save(i,'past',rows);out.update(prior_raw=dig(p));return out
def worker(i):
 o=HOME/'history';old=get435(i);ct=Counter();rows=[]
 with gzip.open(o/f'new_first_{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for q,j in cases(i,'practice',o,ct):
   S,Z,C=zip(*(full(j,t) for t in range(24,48)));rows.append((q['root'],q['x'],S,Z,C,q['tied']));f.write(enc([q,j.raw(24)])+'\n')
 fresh=save(i,'fresh',rows);fresh['counts']=ct;v=dict(old=old,fresh=fresh);wr(o/f'worker_{i}.json',v);return v
if __name__=='__main__':
 o=HOME/'history';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(protocol=dig(HOME/'PROTOCOL.md'),math=dig(HOME/'MATH.md'),code={p:dig(HOME/p) for p in ('history436.py','task436.py')},source_seed=SEED,starts=ST))
 with ProcessPoolExecutor(8) as pp:rr=list(pp.map(worker,range(8)))
 wr(o/'done.json',dict(complete=True,workers=rr));print([(a['old']['n'],a['fresh']['n']) for a in rr],flush=True)

