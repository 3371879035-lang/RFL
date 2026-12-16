"""Offline predictive comparator. Same issued questions/tapes, no new action or credit.
Defined before the learning run finished. Each source, track and stage owns a table;
one practice root one unit at a given stage. Disjoint backoff; no trial/blind fit."""
import json,gzip,sys,csv
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
def read(path):
 with gzip.open(path,'rt',encoding='utf8') as f:
  for line in f: yield json.loads(line)
def keys(z,x,local):
 g=z['g'];sg=x['s'];a=z['menu'][x['j']][0];b=z['menu'][0][0]
 k=(sg,);out=[k]
 k+=((x['label'] if local else None),);out.append(k)
 k+=(x['dy'],x['sensor']);out.append(k)
 k+=(g,x['tick'],a,b);out.append(k)
 return out
def pred(b,ks):
 vs=[b.get(k,np.zeros(4)) for k in ks];p=np.full(4,.25)
 for i,v in enumerate(vs):
  count=v-vs[i+1] if i+1<len(vs) else v
  assert np.min(count)>=-1e-8
  p=(count+12*p)/(count.sum()+12)
 return p
def loss(p,y,s):
 return [(p[s]**2+(1-2*p[s])*y[s]),1-2*(p@y)+p@p]
def run(inp,out):
 out.mkdir();path=inp/'cases.jsonl.gz'
 tables=defaultdict(dict);nr=Counter()
 def tab(z,l,t):return tables[z['i'],z['k'],l,t]
 for z in read(path):
  if z['ph']!='practice':continue
  nr[z['i'],z['k']]+=1
  for t,qs in enumerate(z['q']):
   x=qs['verified'];y=np.bincount(x['tested'],minlength=4)*.25
   for l in [True,False]:
    b=tab(z,l,t)
    for k in keys(z,x,l):
     if k not in b:b[k]=y.copy()
     else:b[k]+=y
 totals=defaultdict(lambda:np.zeros(3));labels=['learned_history','yoked_scalar','copy_once','count_with_fact','count_scalar']
 for z in read(path):
  if z['ph']!='blind':continue
  for t,qs in enumerate(z['q']):
   x=qs['verified'];y=np.bincount(x['tested'],minlength=4)*.25;a=np.eye(4)[x['label']]
   ps=[np.array(x['post']),np.array(qs['same_scalar']['post']),a,*[pred(tab(z,l,t),keys(z,x,l)) for l in (True,False)]]
   for name,p in zip(labels,ps):
    v=np.array([1,*loss(p,y,x['s'])]);totals[z['i'],z['k'],t,name]+=v;totals[-1,'pooled',t,name]+=v
 def final(v):return [int(v[0]),*(v[1:]/v[0]).tolist()]
 sums={str(t):{n:final(totals[-1,'pooled',t,n]) for n in labels} for t in (0,1)}
 fn=out/'result.json';fn.write_text(json.dumps({'practice_roots':sum(nr.values()),'source_training_counts':{str(k):int(v) for k,v in nr.items()},'metrics':['blind_roots','binary_brier','four_class_brier'],'stages':sums,'use':'post-hoc predictive benchmark only, no agent acted with these tables'},indent=2),encoding='utf8')
 with (out/'source_track.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['source','track','stage','method','roots','binary_Brier','four_Brier'])
  for k in sorted(totals):w.writerow([*k,*final(totals[k])])
 print(sums)
if __name__=='__main__':run(P/sys.argv[1],P/sys.argv[2])
