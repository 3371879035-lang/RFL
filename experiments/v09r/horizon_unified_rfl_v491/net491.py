"""Direct intervention effect with three-class auxiliaries, estimated from paired continuations."""
import numpy as np
def xy(rows):
 X=[];Y=[];ID=[]
 for i,z in enumerate(rows):
  for b in z['pairs']:
   sims=[]
   for a,p in zip(b['now'],b['ask']):
    delta=(sum(k for n,k in p['grade'])-sum(k for n,k in a['grade']))/4.
    fail=sum(k==0 for n,k in a['trace'])-sum(k==0 for n,k in p['trace'])
    sims.append([int(np.sign(delta)),fail,delta])
   X.append(b['x']);Y.append(sims);ID.append(i)
 return np.array(X),np.asarray(Y),np.array(ID)
def mixture(z):
 p=np.maximum(z[...,:3],0);p=p/np.maximum(p.sum(-1,keepdims=True),1e-12)
 return p,(p*z[...,3:6]).sum(-1),(p*z[...,6:9]).sum(-1)
def multilevel(x,y,id,seq):
 # One flow, one loss per task. 1024 point and 512 policy roots are independent.
 # A trajectory has exactly one policy effect, irrespective of decision count.
 a=x.mean(0);sd=x.std(0).clip(.04)
 def design(u):return np.c_[np.ones(len(u)),((np.array(u)-a)/sd).clip(-3,3)]
 Q=design(x);w=1/np.bincount(id)[id]
 xx=[(Q.T*w)@Q/len(set(id))];xy=[Q.T@(w*y[:,:,1].mean(1))/len(set(id))]
 S=np.zeros((2,Q.shape[1],Q.shape[1]));T=np.zeros((2,Q.shape[1]));stats=np.zeros(4)
 def fails(trace):return sum(k==0 for n,k in trace)
 for u in seq:
  tests=[b for b in u['blocks'] if b[-1]]
  if not tests:continue
  Z=design([b[-1]['x'] for b in tests]);k=len(Z);mean=Z.mean(0)
  dif=np.array([fails(b[2])-fails(b[1]) for b in tests])
  total=sum(fails(b[0])-fails(b[1]) for b in u['blocks'])
  S[0]+=Z.T@Z/k;T[0]+=Z.T@dif/k
  S[1]+=np.outer(mean,mean);T[1]+=mean*(total/k)
  stats+=[1,k,dif.sum(),total]
 # Equal objective mass on matched single probes, intervened blocks and whole streams;
 # forecast the average return per purchased intervention, not overlapping reward sums.
 gram=(xx[0]+S.sum(0)/len(seq))/3;h=(xy[0]+T.sum(0)/len(seq))/3
 ridge=np.diag([.06]+[.5]*(len(gram)-1))
 W=np.linalg.solve(gram+ridge,h)
 return dict(center=a.tolist(),sd=sd.tolist(),weights=W.tolist(),support=stats.tolist())
def fit(rows,seq):
 x,y,id=xy(rows)
 center=x.mean(0);sd=x.std(0).clip(.02)
 X=np.c_[np.ones(len(x)),((x-center)/sd).clip(-4,4)]
 rng=np.random.default_rng(491);bags=[];tuning=[]
 def solve(W,t):
  R=np.eye(X.shape[1])*160;R[0,0]=64
  return np.linalg.solve((X.T*W)@X+R,X.T@t)
 for _ in range(48):
  w=np.bincount(rng.integers(1024,size=1024),minlength=1024)[id]
  yb=y[np.arange(len(y))[:,None],rng.integers(8,size=(1024,8))[id]]
  cls=[yb[:,:,0]==j for j in (1,-1,0)]
  def model(q):
   return np.array([solve(q,q*c.mean(1)) for c in cls]+[solve(q*c.mean(1),q*(c*yb[:,:,k]).mean(1)) for k in (1,2) for c in cls]+[solve(q,q*yb[:,:,j].mean(1)) for j in (1,2)])
  bags.append(model(w))
  z=np.empty((len(x),11))
  for fold in range(4):
   test=id//256==fold
   z[test]=X[test]@model(w*(~test)).T
  r,e=z[:,9:].T;params=[]
  # Each contrast and its sign reversal have equal mass. Ridge prior centered at identity.
  for j,pred in enumerate([r,e],1):
   slope=(.2+(w*pred)@yb[:,:,j].mean(1))/(.2+(w*pred)@pred)
   params.append([0.,slope])
  tuning.append(params)
 return dict(policy=multilevel(x,y,id,seq),B=np.array(bags).tolist(),center=center.tolist(),sd=sd.tolist(),cal=tuning,fit=len(x),held=len(x),folds=4,classes=[int((y[:,:,0]==j).sum()) for j in (1,-1,0)])
def arrays(d):return {k:np.asarray(v) if k in ('B','center','sd','cal') else v for k,v in d.items()}
def bucket(x):return 0 if x[-2] else 1 if x[-1] else 2
def postX(x,q):
 # Mechanism-dependent geometry and context, never map/mode IDs. No reference
 # to outcomes on the evaluation stream. Smooth nonlinear interactions.
 r,m,info,g,rg,pending,awake,seen,changed=x[-9:]
 a,p,b,da,db,gap,base,gain=x[:8];combo=x[11]
 untried=1-seen-changed
 return np.r_[1.,np.clip(15*q,-3,3),x[11],a,b,p,db,da,
  min(3,base),np.clip(gap,-3,3),np.clip(gain*4,-2,2),x[8:11],x[28:35],
  seen,changed,r,m,info*36,g,rg,pending,awake,r*(1-m),r*m,rg*a,
  (1-r)*gap,rg*base,combo*gap,combo*p,combo*a,combo*db,changed*gap,seen*gain,
  untried*r,untried*a,base*(b-p),abs(b-p),np.sqrt(np.maximum(x[49:54],0)),
  x[-11],x[-10],x[-11]-x[-10],(x[-11]+x[-10])*a,min(3,x[58]),max(0,b-p)*a,db-da,x[14],x[19:23],x[24],x[34]*combo,
  x[-34:-28],x[-28:-23],x[-23:-11],a*np.asarray(x[-23:-11]),gap*np.asarray(x[-23:-11])]
def components(co,x):
 # Five ternary hurdle models, each predicts P(positive), P(negative)
 # (base class tied), and conditional magnitudes above one failure.
 z=np.asarray(co)@x
 z=z.reshape(-1,5,4)
 odds=np.exp(z[:,:,:2].clip(-30,30))
 prob=odds/(1+odds.sum(-1,keepdims=True))
 scale=1+np.maximum(z[:,:,2:],0)
 effect=(prob*scale)@np.array([1.,-1.])
 return effect,prob,scale
def costX(x,z):
 # Smooth price of displacing the best direct deployment. From public pre-action estimates.
 h,a,b,u,v=x[:5];t=x[11];g=b-a
 m=(1-a)/max(.01,a+(1-a)*u)
 replacement=g+m*((b+(1-b)*v)-(a+(1-a)*u))
 return np.array([1.,z[0],t,h-.5,a,b,replacement,t*replacement,g*h,x[8],x[9],x[-33],x[28],x[29],x[-1],x[-2],x[14],x[17],x[34],x[23],x[24],t*g,(v-u),x[-24]])
def predict_net(d,x,adjust=True):
 z=d['B']@np.r_[1.,np.clip((x-d['center'])/d['sd'],-4,4)]
 p,_,_=mixture(z);f,e=z[:,9:].T;c=d['cal']
 f=c[:,0,0]+f*c[:,0,1];e=c[:,1,0]+e*c[:,1,1]
 # Only expected remaining failure savings drives the purchase; escape is an independent endpoint.
 a=d['policy']
 # The price of information is measured against the direct deployment policy.
 joint=np.full(len(f),np.r_[1.,np.clip((x-np.asarray(a['center']))/a['sd'],-3,3)]@a['weights'])
 effects=[]
 if adjust and 'post' in d:
  eff,pdir,mag=components(d['post'],postX(x,joint[0]))
  a,b=d['stack']['mix']
  joint=a*eff.sum(1)/2+b*(np.asarray(d['stack']['direct'])@postX(x,joint[0]));effects=[*pdir.mean(0).ravel().tolist(),*mag.mean(0).ravel().tolist(),*eff.mean(0).tolist()]
  if 'quote' in d:
   w=d['quote'];raw=eff.mean(0)
   # Update the practice contrast, not the meaning of a receipt.
   shift=float(costX(x,raw)@w['offset'])
   effects[-5]+=shift;effects[-2]+=shift
   corrected=eff[:,:3].sum(1)+shift
   base,component=w['stack']
   joint=base*joint+component*corrected
 return [float(f.mean()),float(f.std()),float(joint.mean()),float(e.mean()),float(e.std()),*p.mean(0).tolist(),*z[:,3:9].mean(0).tolist(),float(joint.std()),float((joint>0).mean()),*effects]
if __name__=='__main__':
 from world491 import read,put
 g=fit(read('fork.json'),read('strategy.json'));put('direct.json',g);print(g['classes'],np.mean(g['cal'],axis=0))
