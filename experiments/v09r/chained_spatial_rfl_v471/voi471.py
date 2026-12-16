from loop471 import *
import numpy as np
def failures(log):return sum(y is not None and y[2]==0 for _,_,y in log)
def tally(t,c,held,cache):
 log=list(t.log);left=t.left;j=0
 while left:
  key=(held,j)
  if key not in cache or (cache[key]['y'] is None and cache[key]['n']<left):cache[key]=roll(c,90+j,held,cap=left)
  z=cache[key];n=min(left,z['n']);log.append(['deploy',n,z['y'] if n==z['n'] else None]);left-=n;j+=1
 assert sum(x[1] for x in log)==BUDGET
 return [[sum(n for k,n,y in log if k==s),sum(y is not None and y[2]==0 for k,n,y in log if k==s)] for s in ('entry','probe1','probe2','deploy')]
def branch(c,net,role,m):
 st=begin(c,net,role,m);p=tuple(st['pre']['p']);old=tuple(st['pre']['old']);cache={};t=st['meter'].clone()
 no=tally(t,c,old,cache);ans=pay(t,c,11,old,p,'probe1',True);work,h,q,fx=follow(c,net,role,st,ans,'full',t.left);one=tally(t,c,h,cache);can=q!=h and t.left>=512
 if can:
  pair=pay(t,c,32,h,q,'probe2',False);final=adopt(work,h,q,pair);two=tally(t,c,final,cache)
 else:two=one
 return dict(x1=st['fx'],x2=fx,can2=can,ledger=[no,one,two])
def always():return dict(mean=np.zeros(28),sd=np.ones(28),coef=np.r_[1.,np.zeros(28)],bias=[0.,0.,0.])
def worker(arg):
 global nets
 r,tag,gates=arg
 if 'nets' not in globals():nets=[load(tag+'_'+s+'.pt') for s in ('rfl','ordinary')]
 rows=[]
 for i,(role,net) in enumerate(zip(('rfl','ordinary'),nets)):
  m=mem0()
  if r%2:
   d=context(r);st=begin(d,net,role,m);m,_=decisions(d,net,role,st,gates[i] if gates else always())
  rows.append(branch(context(r,1,int(r%4==3)),net,role,m))
 return dict(root=r,arms=rows)
def cases(tag,code,n,offset=0,gates=None):
 with ProcessPoolExecutor(max_workers=6) as ex:return list(ex.map(worker,[(code*10**12+i,tag,gates) for i in range(offset,offset+n)],chunksize=2))
def ys(a):return [sum(f for _,f in rec) for rec in a['ledger']]
def ridge(items):
 X=np.array([x for x,y in items]);Y=np.array([y for x,y in items]);mu=X.mean(0);sd=np.maximum(X.std(0),.1);F=np.column_stack([np.ones(len(X)),(X-mu)/sd]);reg=np.eye(F.shape[1])*max(3,.3*len(X));reg[0,0]=.001
 coef=np.linalg.solve(F.T@F+reg,F.T@Y)
 return dict(mean=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),bias=[0.,0.,0.])
def phase2(z):return [(v['x2'],ys(v)[1]-ys(v)[2]) for v in z if v['can2']]
def target(v,g):
 n,a,b=ys(v);return n-(b if v['can2'] and prediction(g,v['x2'])>0 else a)
def fit(z,c):
 groups=[v for v in z];train2=phase2(z);both=list(train2)
 for k in range(4):
  g=ridge(phase2([v for i,v in enumerate(z) if i%4!=k]))
  both+= [(v['x1'],target(v,g)) for i,v in enumerate(z) if i%4==k]
 g=ridge(both)
 def correct(j,rows):
  if not rows:return
  # Signed bias correction on fresh counterfactual forks. Shrink to zero rather than fit a hand-tuned buy threshold.
  g['bias'][j]=sum(y-prediction(g,x) for x,y in rows)/(len(rows)+4)
 correct(2,phase2(c))
 for k in (0,1):correct(k,[(v['x1'],target(v,g)) for v in c if v['x1'][k]])
 return g
def fit_gate(tag,basecode,offset=0,n=96):
 raw=cases(tag,basecode,n,offset);cal=cases(tag,basecode+1,96,offset)
 put(tag+'_gatefit.json',raw);put(tag+'_gatecal.json',cal)
 gates=[fit([v['arms'][i] for v in raw],[v['arms'][i] for v in cal]) for i in (0,1)];put(tag+'_gate.json',gates);return gates
def evaluate(data,gates):
 out=[]
 for i,g in enumerate(gates):
  cs=Counter()
  for r in data:
   v=r['arms'][i];n,a,b=ys(v);buy=prediction(g,v['x1'])>0;second=v['can2'] and prediction(g,v['x2'])>0
   u=b if second else a;cs['first_buy']+=buy;cs['second_buy']+=int(buy and second);cs['skipped_nonbeneficial']+=int(not buy and u>=n);cs['skipped_beneficial']+=int(not buy and u<n);cs['gated_fail']+=u if buy else n;cs['stop_fail']+=n;cs['always_fail']+=b;cs['n']+=1
  out.append(dict(cs))
 return out
from collections import Counter
if __name__=='__main__':
 import sys
 tag=sys.argv[1];off=int(sys.argv[2]) if len(sys.argv)>2 else 0;g=fit_gate(tag,2380,off,256);checks=cases(tag,2382,48,off,g);put(tag+'_gatecheck.json',checks);print(evaluate(checks,g))

