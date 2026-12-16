from brain479 import *
def matrix(h,ds):
 v=np.asarray(ds,float);a=np.ravel(h['seq'])
 return np.c_[v,np.broadcast_to(np.r_[a,h['summary']],(len(v),94)),v[:,56:68,None].__mul__(a.reshape(5,18).mean(0)[None,None,:]).reshape(len(v),-1)]
def learn():
 from scipy.optimize import minimize
 rows=read('supp.json');out={}
 for role in ['rfl','ordinary']:
  data=[]
  for u in rows:
   x=matrix(u['h'][1],u['ds']);y=np.asarray(u['y'])
   # Observed repair strata, conditional reproducibility + relative success; same examples for both.
   t=y[:,:,3].mean(0);cond=y[:,:,4].sum(0)
   hit=y[:,:,6].sum(0);win=(y[:,:,4]*y[:,:,3]).sum(0)
   diff=y[:,:,3]-y[:,:,1]-y[:,:,2]+y[:,:,0]
   lab=np.c_[t,win,hit,diff.mean(0) if role=='rfl' else y[:,:,2].mean(0)]
   data.append((x,lab,cond))
  x,y,n=map(np.concatenate,zip(*data[:-32]));center=x.mean(0);sd=x.std(0).clip(.08)
  def design(a):return np.c_[np.ones(len(a)),((a-center)/sd).clip(-4,4)]
  X=design(x);co=[]
  for j in range(4):
   w=n if j in (1,2) else np.ones(len(n));target=y[:,j]
   def loss(b):
    p=X@b
    return np.logaddexp(p,0)@w-target@p+12*(b[1:]@b[1:]), X.T@(sig(p)*w-target)+np.r_[0,24*b[1:]]
   if j==3:coef=np.linalg.solve(X.T@X+30*np.eye(X.shape[1]),X.T@target)
   else:coef=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B').x
   co.append(coef)
  # Held-out listwise reranking by within-history four-way evidence.
  U=[];V=[]
  for a,b,k in data[-32:]:
   score=design(a)@np.array(co).T
   U.append(score-score.mean(0));target=b[:,0]+b[:,2] if role=='rfl' else b[:,0];V.append(target-target.mean())
  u=np.vstack(U);v=np.concatenate(V);rank=np.linalg.solve(u.T@u+np.eye(4),u.T@v)
  out[role]=dict(center=center.tolist(),sd=sd.tolist(),coef=np.array(co).tolist(),rank=rank.tolist())
 put('retrieval.json',out)
@functools.lru_cache(None)
def load(role):return {k:np.array(v) for k,v in read('retrieval.json')[role].items()}
def score(role,h,ds):
 m=load('rfl' if role in ('rfl','ablate') else 'ordinary');a=matrix(h,ds)
 return np.c_[np.ones(len(a)),((a-m['center'])/m['sd']).clip(-4,4)]@(m['coef'].T@m['rank'])
if __name__=='__main__':learn()
