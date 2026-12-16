"""Assemble the new model's actual public inputs (no rollout engine, task ID or judge values)."""
import numpy as np
from features414 import programs,encode
def field(t,j,key):
 d=t[key];return d[j] if j in d else d[str(j)]
def make_public(trace,r):
 tar=[r['f']['pre'],r['f']['other']];tar=tar if r['base']<0 else [r['base'],next(v for v in tar if v!=r['base'])];m=list(dict.fromkeys(tar+list(range(6))));ps=programs(r['opts']);cx,x=encode(trace,r['g'],r['opts'],ps);ids=[r[n] for n in ('q','a','b')];ys=[list(field(r[n],j,'y'))+list(field(r[n],j,'loc')) for n,j in zip(('one','two','three'),ids)]
 c=np.array([[sum(v==j for v in ids),sum(y[1] for v,y in zip(ids,ys) if v==j)] for j in tar],int);rel=lambda a,b:len(set(ps[a])&set(ps[b]))/len(set(ps[a])|set(ps[b]))
 hist=np.concatenate([np.r_[np.eye(4)[int(y[0])],y[1]/2,y[2:]] for y in ys]);root=np.r_[cx,x[ids].ravel(),x[tar].ravel(),hist,c.ravel(),r['base']>=0].astype('float32');X=np.array([np.r_[x[j],[j==s for s in (*ids,*tar)],[rel(j,s) for s in (*ids,*tar)]] for j in m],'float32')
 return dict(root=root,px=X,targets=tar,menu=m,stats=c,inc=int(r['base']>=0),rules={j:[r['opts'][h] for h in ps[j]] for j in m})

