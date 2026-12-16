"""Reprice opportunity cost D-P on independent training streams, then combine OOF."""
from onpolicy491 import *
from net491 import costX
def reprice(data):
 rec=[]
 for i,u in enumerate(data):
  for b in u['rows']:
   v=b['value'];raw=v[-5:];x=b['x']
   rec.append([i,costX(x,raw),b['now']-b['restore']-raw[0],v[2],sum(raw[:3]),b['now']-b['ask'],1/len(u['rows'])])
 g,X,res,direct,base,y,w=map(np.asarray,zip(*rec))
 def solve(mask):
  a=X[mask];z=a.T*w[mask];pen=np.diag([8.,1.,12.]+[32.]*(a.shape[1]-3))
  return np.linalg.solve(z@a+pen,z@res[mask])
 err=np.empty_like(y,dtype=float)
 for k in range(4):
  valid=(g%4)==k;err[valid]=X[valid]@solve(~valid)
 v=np.c_[direct,base+err]
 def obj(i,j):return w@((v@[i,j]-y)**2)+.25*((i-.25)**2+(j-.5)**2)
 loss,a,b=min((obj(i/20,j/20),i/20,j/20) for i in range(21) for j in range(21-i))
 return dict(offset=solve(g>=0).tolist(),stack=[a,b],n=len(y),loss=loss,oof_raw=float(w@(res**2)),oof=float(w@((err-res)**2)))
if __name__=='__main__':
 assert not (D/'quote.json').exists()
 with ProcessPoolExecutor(12) as ex:data=list(ex.map(sample,roots('inq')))
 put('quotation.json',data)
 b=reprice(data);put('quote.json',b);print(len(data),b)
