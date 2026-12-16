"""Estimate the reduced-form H contrast, not the duration of the first trial."""
from pathlib import Path
import json
import numpy as np
def targets(a,b):
 def f(s):return sum(y==0 for n,y,k in s['trace'])
 def paid(s):return sum(n for n,y,k in s['trace'] if k=='probe')/256
 rows=[]
 for stay,move in zip(a,b):
  i=stay['trace'][0][1];q=move['trace'][0][1]
  rows.append([f(stay)-f(move),int(q>i),int(i>q),move['delay']==2,stay['delay']==2,
               move['end'][1]-stay['end'][1],paid(stay)-paid(move)])
 return np.mean(rows,0)
def fit():
 by={'reuse':[],'revise':[]}
 for name in ['horizon','delayed']:
  data=json.loads(Path(name+'_data.json').read_bytes())
  for j,u in enumerate(data):
   for row in u['rows']:
    for q,(_,task,src,x) in enumerate(row['bids']):
     a,b=row['branches'][0],row['branches'][1+q]
     by[task].append((x,targets(a,b),j/len(data)))
 out={}
 for task,records in by.items():
  x,y,g=map(np.array,zip(*records));tr=g<.625;cal=(g>=.625)&(g<.8125);val=g>=.8125
  # Learned continuation value plus task-specific nuisance outcomes.
  # A prior from equal-tape warm-up is available to predict escape, NOT cumulative loss.
  penalty=np.diag([.75]+[10.]*(x.shape[1]-1))
  penalty[-14:,-14:]=np.eye(14)*1.25
  beta=np.linalg.solve(x[tr].T@x[tr]+penalty,x[tr].T@y[tr])
  raw=x@beta
  # Calibrate each of the seven outcomes, with partially pooled intercepts and slopes for delayed cases.
  coeff=[];p=[]
  for k in range(y.shape[1]):
   d=x[:,-14];z=np.c_[np.ones(len(x)),raw[:,k],d,d*raw[:,k]]
   reg=np.diag([4.,.25,8.,.5])
   a=np.linalg.solve(z[cal].T@z[cal]+reg,z[cal].T@y[cal,k]+reg[:,1])
   coeff.append(a);p.append(z@a)
  out[task]=[beta.T.tolist(),np.array(coeff).tolist()]
  est=np.array(p).T
  print(task,'n',tr.sum(),cal.sum(),val.sum(),'H MSE,zero',((est[val,0]-y[val,0])**2).mean(),(y[val,0]**2).mean())
  for tag,idx in [('all',val),('delayed',val&(x[:,-14]>0))]:
   print(tag,idx.sum(),'forecast',est[idx].sum(0),'actual',y[idx].sum(0))
 return out
