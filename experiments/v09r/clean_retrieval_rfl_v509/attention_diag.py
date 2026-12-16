"""After stop: replay saved tokens only. No episodes or labels generated."""
from core509 import *
from audit509 import raw,save
res={}
data=raw('T.transfer')
for name in ('r','s'):
 w=load(name)
 arms={}
 for view in ('Summary','Full'):
  values=[];ds=[]
  for row in data:
   Q=row['Q'];f=row['f'];v=row['receipt']['Full'];q=Q[row['a']]
   s=State(0,[],name);s.observe((),row['H'],False)
   x=s.query(Q,56);m=history(s.M+[(0,token(q,v,False))],0)
   if view=='Summary':m[1,42:CUT]=0;x=x[:,:X]
   else:x=np.c_[x[:,:BASE],rel(Q,v)]
   a=relu(dense(relu(dense(m,w,'ev.0')),w,'ev.2'))
   b=relu(dense(relu(dense(x,w,'op.0')),w,'op.2'))
   k=np.split(dense(a,w,'kv'),2,axis=-1)[0]
   z=(dense(b,w,'query')@k.T)/12
   values.extend(prob(z[f,1]-z[f,0]))
   p=row['pred']
   ds.append(p['Internal' if name=='r' and view=='Summary' else ('Strong' if name=='s' else '')+view][f,2].argmax()!=p[('Strong' if name=='s' else '')+'Pre'][f,2].argmax())
  V=np.array(values)
  arms[view]=dict(n=len(V),mean=float(V.mean()),quantiles=np.quantile(V,[0,.25,.5,.75,.95,1]),changed=int(sum(ds)))
 res[name]=arms
save('attention_diag.json',res)
print(res)
