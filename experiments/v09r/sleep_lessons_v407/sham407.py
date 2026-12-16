"""Same outer teaching costs; break only which issued contrast lesson received which downstream feedback."""
from pathlib import Path
import sys,os,json,pickle
for a in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[a]='1'
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=1,default=lambda v:v.tolist())
def fit(arg):
 r,d,i=arg;md=r/'models'/str(i);sub=r/'capture'/str(i);limit=j(md/'exit.json')['counts']
 dt={};counts={k:Counter() for k in 'UT'}
 for w in range(limit['practice']['waves']):
  f=sub/f'{w:03}_practice';issued=j(f/'issued_courses.json')
  for k in 'UT':
   X=np.asarray(issued[k]['features']);feat=[];reward=[]
   a,b,c=dt.setdefault(k,[np.eye(X.shape[1])*8,np.zeros(X.shape[1]),np.zeros(X.shape[1])])
   for one in j(f/(k+'_cases.json')):
    if 'students' not in one:continue
    job=one['arms']['random'];vals=one['students'];reward.append(vals['1']['loss']-vals[str(job)]['loss']);feat.append(X[job-2])
   if reward:
    n=len(reward);rng=np.random.default_rng(4076737+int(k=='T')+i*92883+w*338401);idx=rng.permutation(n);xx=np.stack(feat);yy=np.array(reward)
    a+=xx.T@xx;b+=xx.T@yy;c+=xx.T@yy[idx];counts[k]['n']+=n;counts[k]['nonidentical_targets']+=int(np.sum(yy!=yy[idx]));counts[k]['waves']+=1
 with (md/'final.pkl').open('rb') as f:actual=pickle.load(f)
 weights=dict()
 for k,(a,b,c) in dt.items():
  assert actual[k].n==counts[k]['n'] and np.allclose(a,actual[k].A) and np.allclose(b,actual[k].B) and np.allclose(np.linalg.solve(a,b),actual[k].w)
  weights[k]=np.linalg.solve(a,c)
 # Only issued pre-recipient course inputs are opened here, never BLIND outcomes or scores of the students.
 locks={}
 for it in range(limit['blind']['waves']):
  w=f'{it:03}_blind';issued=j(sub/w/'issued_courses.json');locks[w]={}
  for k in 'UT':
   X=np.asarray(issued[k]['features']);locks[w][k]=int(np.argmax(X@weights[k]))+2
 put(d/f'{i}_frozen.json',dict(shuffled_weight=weights,counts=counts,choices=locks));return i
def readresults(out,d,ids):
 total=Counter();group={}; 
 for i in ids:
  sub=out/'capture'/str(i);rec=j(d/f'{i}_frozen.json');c=Counter()
  for w,by in rec['choices'].items():
   for k,n in by.items():
    for r in j(sub/w/(k+'_cases.json')):
     if 'students' not in r:continue
     real=r['arms']['learned'];s=r['students'][str(real)];o=r['students'][str(n)];dv=o['loss']-s['loss']
     score=lambda m:sum(f['y'][str(m['nom'])][1] for f in r['future'])/3 if m['keep'] else 0.
     c['n']+=1;c['sham_loss_sum']+=o['loss'];c['sham_pre_sum']+=o['before_loss'];c['sham_keep']+=o['keep'];c['sham_utility_delta_sum']+=score(o);c['real_brier_gain']+=dv;c['real_utility_gain']+=score(s)-score(o);c['different_course']+=real!=n;c['wins']+=dv>1e-12;c['losses']+=dv< -1e-12;c['ties']+=abs(dv)<=1e-12
  total.update(c);group[str(i)]=c
 put(d/'comparison.json',dict(all=total,by_source=group));print(json.dumps(total))
def main():
 r=P/sys.argv[1];d=P/sys.argv[2];phase=sys.argv[3];ids=j(r/'start.json')['sources']
 if phase=='issue':
  d.mkdir()
  with ProcessPoolExecutor(min(4,len(ids))) as ex:assert list(ex.map(fit,[(r,d,i) for i in ids]))==ids
 elif phase=='score':readresults(r,d,ids)
 else:raise ValueError(phase)
if __name__=='__main__':main()

