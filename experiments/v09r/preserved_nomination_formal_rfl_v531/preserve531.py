import numpy as np
from functools import lru_cache
from switch530 import typed

def features(raw,axis):
 p=1/(1+np.exp(-np.clip(raw.astype(float),-30,30)))
 f=axis-1
 z=p[1:,[5,6,7+f,8-f,f,1-f,2]]
 return p,z-z.mean(0)

def nominate(raw,Q,axis,beta):
 p,z=features(raw,axis)
 g=p[1:,5]-p[1:,6]+z@beta
 j,k=1+np.argsort(-g,kind='stable')[:2]
 x=np.r_[p[j,5:9],g[j-1]-g[k-1],p[j,2]-p[0,2],p[0,2],p[j,2],p[j,:2],p[0,:2],int(axis==1),int(not Q[j]),int(len(Q[j])==2),(j//2)/7,g.std(),p[j,6+axis]]
 return int(j),x

@lru_cache(None)
def models():return dict(np.load('matched531.npz'))
def selection(name,out,Q,axis):
 m=models();j,x=nominate(out,Q,axis,m[name+'rank'].mean(0))
 w=m[name];t=w@np.r_[1.,typed(x) if w.shape[1]==26 else x]
 return dict(j=j,pick=j if t.mean()>0 else 0,delta=float(t.mean()),features=x)

if __name__=='__main__':
 from stats528 import raw,read,save,sha,Path
 from post530 import fit
 path=Path('../code2_resolve_formal_rfl_v530/dev')
 files=read('before530.json')
 def get(tag):
  for ext in ['plan','grade']:assert sha(path/(tag+'.'+ext))==files['dev/'+tag+'.'+ext]
  data={a:[] for a in 'rsd'}
  for v,(q,y,n) in zip(raw(path/(tag+'.plan')),raw(path/(tag+'.grade')),strict=True):
   arm=v['arm'];out=v['arms'][arm]['out'];assert q==v['q'] and y.shape==(32,16)
   data[arm].append((v['r'],out,q,v['v']['bit'],(y==3).sum(0)))
  assert len(set(map(len,data.values())))==1
  return data
 dataset=get('post');test=get('trial');report={};coefs={}
 for a,rows in dataset.items():
  assert not ({q[0] for q in rows}&{q[0] for q in test[a]})
  fold=np.array([r%4 for r,*_ in rows])
  Z=[];Y=[]
  for r,out,q,axis,y in rows:
   p,z=features(out,axis);delta=(y[1:]-y[0])/32-(p[1:,5]-p[1:,6])
   Z.append(z);Y.append(delta-delta.mean())
  Z=np.array(Z);Y=np.array(Y)
  rank=np.stack([fit(Z[fold!=i].reshape(-1,7),Y[fold!=i].ravel())[1:] for i in range(4)])
  coefs[a+'rank']=rank
  def process(row,b):
   r,out,q,axis,y=row;j,x=nominate(out,q,axis,b)
   return x,y[j]-y[0]
  x,t=map(np.array,zip(*(process(row,rank[row[0]%4]) for row in rows)))
  v,u=map(np.array,zip(*(process(row,rank.mean(0)) for row in test[a])))
  score=v[:,0]-v[:,1];best=u[score>0].sum();method='raw'
  w=np.zeros((4,19));w[:,1:3]=[1.,-1.]
  def sums(s):return dict(accept=int((s>0).sum()),net=int(u[s>0].sum()),rejected=int(u[s<=0].sum()))
  report[a]=dict(train=len(x),trial=len(v),raw=sums(score),beta=rank.mean(0))
  for k,X,V in [('calibrated',x,v),('typed',np.array(list(map(typed,x))),np.array(list(map(typed,v))))]:
   c=np.stack([fit(X[fold!=i],t[fold!=i]/32) for i in range(4)])
   val=V@c[:,1:].mean(0)+c[:,0].mean()
   z=sums(val);report[a][k]=z
   if z['accept']<len(u) and z['rejected']<=0 and (z['net']>best or (z['net']==best and method=='raw')):
    w=c;method=k;best=z['net']
  coefs[a]=w;report[a]['winner']=method
 np.savez('matched531.npz',**coefs)
 save('fit531.json',report);print(report)
