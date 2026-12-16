from ports395 import *
from world394 import eye,enc,zx,later
def observed(o4,o5,exe4):return np.r_[enc(o5)[:7]-enc(o4)[:7],eye(o5[9]),eye(exe4)].astype(np.float32)
def data4(x,u):return np.r_[x,eye(u)].astype(np.float32)
def aux(pa,pb):
 def live(tr):return np.r_[eye(tr[5][2]),tr[6][0][1:8] if len(tr)>6 else [np.nan]*7,float(len(tr)>6)]
 a,b=live(pa),live(pb);v=a-b;return np.where(np.isfinite(v),np.sign(np.nan_to_num(v))+1,3).astype(int)
TN=('x','root','u','g','o','a','T','A')
def make(z,h,u,a,ref,pb,pa):
 # Both histories include identical early and t4 actions/receipts leading to the real t5 opportunity.
 (bb,tb),(ba,ta)=pb,pa;assert len(tb)>5 and len(ta)>5 and tb[:5]==ta[:5] and tb[5][:2]==ta[5][:2];o4=tb[4][0]+[tb[4][1]];o5=tb[5][0]+[tb[5][1]];return (data4(z['x'][h],u),int(z['ids'][h]),int(u),int(z['g'][h]),observed(o4,o5,tb[4][2]),int(a),int(ref)*16+int(bb)*4+int(ba),aux(ta,tb))
def packt(rows):return {k:np.array(v,dtype=np.float32 if k in ('x','o') else np.int64) for k,v in zip(TN,zip(*rows))}
def merg(a,b):return {k:np.concatenate([a[k],b[k]]) for k in TN} if b else a
def build(i):
 C=js(ROOT/'timing_contract.json');base=LAST/'run1'/str(i);mem={k:{} for k in K};ct=Counter()
 for j in range(C['archive_waves']):
  d=base/f'{j:03}_practice';jf=d/'experienced_interventions.json'
  if not jf.exists():continue
  fs=js(jf);zz=arr(d/'public_before.npz');paths={}
  with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    if l.startswith('["finished",'):
     line=json.loads(l);paths[line[1]]=(line[7],line[8],line[2:5],line[9])
  for k in K:
   z=pubz(zz,k)
   for ar in ('directed','practice'):
    for q in fs[k+'/'+ar]:
     h=q['h'];root=int(z['ids'][h]);ref=paths[q['ref']][0];assert ref==q['B']
     for p in (0,2):
      b,a=[paths[ep['id']] for ep in q['paths'][p:p+2]];assert b[2]==a[2]==[k,h,root]
      if len(b[1])<=5:assert b[1]==a[1];ct['ended_before_late']+=1;continue
      u,a0=b[3][4],a[3][5];assert u==a[3][4] and b[3][5]==b[1][5][1];key=(root,u,a0);rec=make(z,h,u,a0,ref,b[:2],a[:2])
      if key in mem[k]:
       assert all(np.array_equal(x,y) for x,y in zip(mem[k][key],rec));ct['duplicate_not_counted']+=1
      else:mem[k][key]=rec;ct[k]+=1
 p=ROOT/'timing_history'
 for k in K:npz(p/(str(i)+k+'.npz'),**packt(list(mem[k].values())))
 put(p/(str(i)+'.json'),dict(source=i,rows=ct));return i
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 (ROOT/'timing_history').mkdir()
 with ProcessPoolExecutor(max_workers=4) as pp:
  for v in pp.map(build,range(8)):print('source',v,flush=True)

