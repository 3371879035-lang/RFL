"""Pure inference from public pre-purchase features; no field labels or regime flags."""
from engine442 import V,np,rd,dig
def sigmoid(x):return np.exp(-np.logaddexp(0.,-x))
def forward(x,p):
 h=(x-p['xm'])/p['xs'];h=h@p['w1'].T+p['b1'];h=h*sigmoid(h);h=h@p['w2'].T+p['b2'];h=h*sigmoid(h);h=h@p['w3'].T+p['b3']
 prob=sigmoid(h[...,0]);conditional=h[...,1]*p['s1'];timepart=h[...,2]*p['s2'];raw=prob*conditional+timepart
 return raw,np.stack([prob,conditional,timepart],-1)
def predict_one(x,p):
 raw,parts=forward(x,p);avg=p['mean'];off,b=p['line'];return avg+off+b*(raw-avg),parts
class RouteSelector:
 def __init__(self):
  k=rd(V/'fit'/'lock.json');self.models={}
  for name in ('learned','shuffle','quarter'):
   s=V/'fit'/(name+'.npz');assert dig(s)==k['models'][name]['sha']
   with np.load(s) as f:self.models[name]=dict(f)
 def predict(self,x):
  preds={};parts=None
  for name,p in self.models.items():
   y,t=predict_one(x,p);preds[name]=y.tolist()
   if name=='learned':parts=t
  preds['mean_only']=self.models['learned']['mean'].tolist()
  return preds,parts.tolist()

