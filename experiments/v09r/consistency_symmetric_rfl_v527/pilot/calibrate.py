import numpy as np
def fit(X,y):
 mu=X.mean(0);sd=X.std(0);sd[sd==0]=1
 Z=(X-mu)/sd
 w=np.linalg.solve(Z.T@Z+len(X)*.05*np.eye(X.shape[1]),Z.T@(y-y.mean()))/sd
 return np.r_[y.mean()-mu@w,w]
def compute(plans,labels,w=None):
 out={};report={}
 for k in ['r','s','d','off']:
  data=[]
  for g,(q,y,_) in zip(plans,labels,strict=True):
   if k not in g['arms']:continue
   h=g['arms'][k];x=h['features'];j=h['j']
   probs=1/(1+np.exp(-np.clip(h['out'][1:,5:7].astype(float),-30.,30.)))
   assert j==1+int(np.argsort(-(probs[:,0]-probs[:,1]),kind='stable')[0])
   data.append((g['r']%4,x,int((y[:,j]==3).sum()-(y[:,0]==3).sum())))
  folds,X,t=map(np.array,zip(*data))
  o,ab=X[:,13:15].T;b=1-o-ab
  ext=np.c_[X,b,*[x[:,None]*X[:,2:4] for x in (ab,b,o)]]
  if w is None:
   for name,F in [('calibrated',X),('typed',ext)]:
    out[k+name]=np.stack([fit(F[folds!=i],t[folds!=i]/32) for i in range(4)])
   continue
  raw=np.zeros((4,19));raw[:,1:3]=[1,-1];out[k]=raw
  keep=X[:,0]>X[:,1];best=int(t[keep].sum())
  a=dict(n=len(t),raw=best,winner='raw')
  for name,F in [('calibrated',X),('typed',ext)]:
   coeff=w[k+name];q=(np.c_[np.ones(len(F)),F]@coeff.T).mean(1)>0
   plus,minus=int(t[q].sum()),int(t[~q].sum())
   a[name]=[int(q.sum()),plus,minus]
   if (~q).any() and minus<=0 and (plus>best or (plus==best and a['winner']=='raw')):
    out[k]=coeff;best=plus;a['winner']=name
  report[k]=a
 return out if w is None else (out,report)
