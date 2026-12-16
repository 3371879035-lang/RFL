"""Reprice the actual proposed inquiries on entirely separate training streams."""
from onpolicy490 import *
def reprice(data):
 features=[];y=[];w=[]
 for u in data:
  for b in u['rows']:
   p=b['value'][2];x=b['x']
   features.append([1,p,x[11],p*x[11],x[-33]])
   y.append(b['now']-b['ask']);w.append(1/len(u['rows']))
 X=np.array(features);W=np.array(w);R=np.diag([64.,2.,96.,4.,10.])
 return np.linalg.solve((X.T*W)@X+R,X.T@(W*y)+R[:,1]).tolist()
if __name__=='__main__':
 assert not (D/'quote.json').exists()
 with ProcessPoolExecutor(11) as ex:data=list(ex.map(sample,roots('inq')))
 put('quotation.json',data)
 b=reprice(data);put('quote.json',b);print(len(data),b)
