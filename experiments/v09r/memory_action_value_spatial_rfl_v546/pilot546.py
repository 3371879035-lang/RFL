from train546 import *
from audit546 import ci
import exclusive as e
P=21810000000000000
old=Path('../conditional_rescue_rank_spatial_rfl_v545')
def init():
 global w,cfg
 w=[weights(old/'dev'/f'{j}r2.npz') for j in range(3)]
 cfg=rd(old/'dev'/'calibration.json')['r']
def collect(job):
 train,i=job;r=root(P,10 if train else 20,i,train)
 c=W.context(r);other=W.context(r,0,1)
 M,q,_,_=block(c,0,W.incumbent(c),[],0,'r',(w,cfg))
 ctx=other if not train or i%2 else c
 h=(M+[packet(q,play(ctx,60000,q),1)])[-L:]
 Q=proposals(h)[0]
 x,t=inputs(h,Q,'r',1);p=predict(w,'r',h,Q,1)
 z=e.descriptor(p,x,t)
 Y=np.array([[W.roll(ctx,1000000+200+j,u)['y'][2] for j in range(16)] for u in Q])
 strict=not train and all(sum(W.roll(c,1000000+b+j,q)['y'][2] for j in range(8))>=4 and sum(W.roll(other,1000000+b+j,q)['y'][2] for j in range(8))<=2 for b in (0,100))
 return z,Y,p,r,strict,state(h)[2]
def evaluate(rows,models):
 rec=[]
 for z,y,p,r,strict,prior in rows:
  scores=[valueof(p,'r')]+[e.project(p,z,m) for m in models]
  hits=y.sum(1);truth=(hits-hits[0])/16
  J=[int(np.argmax(v[1:])+1) if len(v)>1 else 0 for v in scores]
  rec.append(dict(root=r,strict=strict,prior=prior,nom=[int(hits[j]-hits[0]) for j in J],picks=J,
   mse=[float(np.var(truth-v)) for v in scores],scores=[v.tolist() for v in scores],Y=y.tolist()))
 groups={}
 for name,test in [('seen',True),('unseen',False)]:
  for suffix in ('','_strict','_prior'):
   g=[r for r in rec if r['root']%2==test and (not suffix or r['strict'] and (suffix=='_strict' or r['prior']))]
   n,m=[np.array([v[t] for v in g]) for t in ['nom','mse']]
   groups[name+suffix]=dict(n=len(n),tot=n.sum(0).tolist(),mse=m.mean(0).tolist(),geo_vs_plain=ci(n[:,2]-n[:,1]),plain_vs_base=ci(n[:,1]-n[:,0]))
 h=groups['unseen_strict'];s=groups['seen_strict']
 good=h['tot'][2]>max(h['tot'][:2]) and h['mse'][2]<h['mse'][1] and sum(g['tot'][2]-g['tot'][1] for g in [s,h])>0
 return rec,groups,int(good)
if __name__=='__main__':
 import pickle
 put('PILOT_LOCK.json',{x:digest(x) for x in ('PILOT.md','pilot546.py','exclusive.py','space546.py','world546.py','policy546.dll')})
 with Pool(11,initializer=init) as pool:
  for tr,n in [(True,1024),(False,768)]:
   rows=[]
   for row in pool.map(collect,[(tr,i) for i in range(n)],chunksize=3):
    rows.append(row)
    if len(rows)%256==0:stamp(tr,len(rows))
   with open(f'pilot_{int(tr)}.pkl','xb') as f:pickle.dump(rows,f)
   if tr:
    models=[e.fit(rows,j) for j in (0,1)];put('pilot_fit.json',models)
 rec,groups,g=evaluate(rows,models)
 put('pilot_rows.json',rec);put('recipe.json',dict(bits='1000',geo=g,groups=groups))
 stamp(groups,g)
