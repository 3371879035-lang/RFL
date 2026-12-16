"""Check chronological spending and recompute discovery counts from the two already purchased branches, not from a reported return."""
from pathlib import Path
import json,gzip
import numpy as np
from collections import Counter
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_text(encoding='utf8'))
def run():
 r=P/'run1';d=r/'question_credit';M=j(d/'all.json')['metrics'];cc=Counter()
 for i in j(r/'start.json')['cfg']['sources']:
  last=-1;seen=Counter();ask={};nums=Counter();ver=Counter()
  with gzip.open(d/f'{i}_trace.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    q=json.loads(l);tag,j0,k,t=q[:4]
    if j0!=last:
     assert not ask and j0>last;last=j0;opened=False;source=j(r/str(i)/f'{j0:03}_practice'/'source_actual_facts.json');Y=j(r/str(i)/f'{j0:03}_practice'/'witness_actual_and_update.json')['receipts'];base=seen.copy()
    if tag=='ask':
     assert not opened and q[4]==base[k] and (k,t) not in ask;ids,sc,explore=q[7:];assert ids['learned']==(ids['coin'] if explore or sc[0]==sc[1] else int(np.argmax(sc)));ask[k,t]=q
    else:
     opened=True;v=ask.pop((k,t));facts=[Y[k][s][t] for s in ('inquire','yoked')];ss=source[k]['inquire'][t];assert [e['actual']['root'] for e in facts]==q[4] and v[5]==ss['root'];g=ss['g'];B=ss['B'];U=lambda z:-1 if B&~z else int(bool(z&~B&g));old=np.argmax([U(ss[m]) for m in ('c','N','L','R')]);targets=[]
     for e in facts:
      a=e['actual'];B=a['B'];vs=[U(a[m]) for m in ('c','N','L','R')];targets.append(int(max(vs)>vs[old]))
     assert targets==q[5] and q[6]==v[7]['learned'] and q[7]==targets[q[6]];seen[k]+=1;cc['single_received_labels']+=1
     for s,a in v[7].items():nums[k+'/'+s]+=targets[a];ver[k+'/'+s]+=1
  assert not ask
  x=j(d/f'{i}.json')['metrics']
  for n,z in x.items():assert nums[n]==z['falsifies'] and ver[n]==z['n'];cc[n]+=nums[n]
 for k,z in M.items():assert cc[k]==z['falsifies']
 with (d/'chronology.json').open('x',encoding='utf8') as f:json.dump(dict(independently_reconstructed=cc),f)
if __name__=='__main__':run()
