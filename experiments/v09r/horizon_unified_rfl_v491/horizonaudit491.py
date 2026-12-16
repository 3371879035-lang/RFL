"""Rebuild horizon targets and verify fits from the numeric ledgers. No controller imports."""
from pathlib import Path
import json,numpy as np
from collections import Counter
from functools import lru_cache
def read(name):
 return json.loads(Path(__file__).with_name(name+'.json').read_bytes())
@lru_cache(None)
def pars():
 return {k:tuple(map(np.array,row)) for k,row in read('horizon').items()}
def eval_bid(task,x):
 beta,c=pars()[task]
 y=beta@x
 price=c[:,0]+x[-14]*c[:,2]+y*(c[:,1]+x[-14]*c[:,3])
 price[1:5]=np.clip(price[1:5],0,1)
 return min(0,price[0]) if price[1]<price[2] else price[0],price
def check(m):
 data={'reuse':[],'revise':[]};tally=Counter()
 for label in ('horizon','delayed'):
  samples=read(label+'_data')
  assert [s['r'] for s in samples]==m[label]
  reps=3 if label=='horizon' else 6
  for idx,s in enumerate(samples):
   assert s['role']==('rfl','ordinary')[(s['r']//2)%2]
   tally[label+'_steps']+=s['base']
   tally[label+'_cases']+=len(s['rows'])
   for u in s['rows']:
    h=u['left'];assert 256<=h<=1536 and u['pre']
    if label=='delayed':
     y,k,t,d,g,b=u['evidence'];assert y==0 and k==2 and 0<=b<t<d<g
     assert [a[2] for a in u['bids']]==['independent','upstream']
     assert u['programs'][1][9]<0 and 0<=u['programs'][2][9]<8
    assert len(u['ids'])==len(set(u['ids']))==len(u['branches'])==1+len(u['bids'])
    traces=[]
    for experiments in u['branches']:
     assert len(experiments)==reps
     a=[]
     for z in experiments:
      path=z['trace'];assert path[0][2]=='deploy' and sum(t[0] for t in path)==h and path[0][1]!=None
      tally[label+'_steps']+=h+z['end'][0]
      tally['followup_probes']+=sum(f[2]=='probe' for f in path)
      tally['followup_reviews']+=sum(f[2] in ('review','verify') for f in path)
      a.append([sum(t[1]==0 for t in path),path[0][1],int(z['delay']==2),z['end'][1],sum(t[0] for t in path if t[2]=='probe')/256])
     traces.append(np.array(a))
    ref=traces[0]
    for k,(j,task,source,x) in enumerate(u['bids'],1):
     assert j==u['ids'][k] and (task=='reuse')==(source=='historical') and abs(x[18]*1536-h)<1e-6
     if label=='delayed' and k==2:assert x[-14]==x[-13]==1
     b=traces[k];delta=b-ref
     y=np.column_stack([-delta[:,0],delta[:,1]>0,delta[:,1]<0,b[:,2],ref[:,2],delta[:,3],-delta[:,4]]).mean(0)
     data[task].append((idx/len(samples),x,y,source,label))
 out={'tallies':dict(tally)}
 for name,rows in data.items():
  frac,x,y,src,lab=map(np.asarray,zip(*rows))
  train=frac<.625;val=frac>=.8125;cal=~(train|val)
  beta,c=pars()[name]
  penalty=np.full(beta.shape[1],10.);penalty[0]=.75;penalty[-14:]=1.25
  v=x@beta.T
  assert np.max(abs(x[train].T@(v[train]-y[train])+penalty[:,None]*beta.T))<1e-5
  for k in range(7):
   a=x[cal,-14];z=v[cal,k];mat=np.column_stack((np.ones(len(a)),z,a,z*a))
   assert abs(mat.T@(mat@c[k]-y[cal,k])+[4,.25,8,.5]*(c[k]-[0,1,0,0])).max()<1e-5
  pred=np.stack([eval_bid(name,u)[1] for u in x])
  accepted=(pred[:,0]>0)&(pred[:,1]>=pred[:,2])
  def show(i):
   r=pred[i];o=y[i]
   if not len(o):return {'n':0}
   return dict(n=len(o),target=o.sum(0).tolist(),forecast=r.sum(0).tolist(),mse=((r-o)**2).mean(0).tolist(),zero=(o**2).mean(0).tolist())
  d=val&(src=='upstream')&(lab=='delayed')
  out[name]=dict(train=int(train.sum()),cal=int(cal.sum()),validation=show(val),positive=show(val&accepted),
    delayed=show(d),missed=show(d&~accepted),independent=show(val&(src=='independent')),negative=show(val&~accepted))
 return out

def dp(x,v):
 a,p,q,b,c=x[:5];k=x[11]
 proxy=q-p+((1-p)/max(.01,p+b*(1-p)))*(q+(1-q)*c-p-(1-p)*b)
 return [1,v,k,a-.5,p,q,proxy,k*proxy,(q-p)*a,x[8],x[9],x[-33],x[28],x[29],x[-1],x[-2],x[14],x[17],x[34],x[23],x[24],k*(q-p),c-b,x[-24]]
def pricing(prices):
 rows=[]
 for i,z in enumerate(prices):
  for b in z['rows']:
   v=b['value'];r=v[-5]
   rows.append((i,dp(b['x'],r),b['now']-b['restore']-r,v[2],sum(v[-5:-2]),b['now']-b['ask'],1/len(z['rows'])))
 ids,x,y,v,f,t,w=map(np.asarray,zip(*rows));out=read('quote')
 R=np.diag([8,1,12]+[32]*(x.shape[1]-3))
 def fit(i):return np.linalg.solve(x[i].T@(w[i,None]*x[i])+R,x[i].T@(w[i]*y[i]))
 assert np.allclose(fit(ids>=0),out['offset']) and len(x)==out['n']
 err=np.zeros(len(x))
 for j in range(4):
  mask=ids%4==j;err[mask]=x[mask]@fit(~mask)
 assert np.isclose(w@(err-y)**2,out['oof']) and np.isclose(w@y**2,out['oof_raw'])
 def loss(a,b):return np.sum(w*(t-a*v-b*(f+err))**2)+.25*((a-.25)**2+(b-.5)**2)
 best=min(loss(k/20,l/20) for k in range(21) for l in range(21-k))
 assert np.isclose(best,out['loss']) and np.isclose(best,loss(*out['stack']))
 return out
