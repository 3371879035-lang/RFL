"""Price only the incumbent planner's nominated inquiry. Intervene on matched continuations."""
from calibrate490 import *
from fork490 import pair,failures
from net490 import postX,bucket
import copy
def sample(r):
 role=roles[(r//2)%2];g=read('pilot.json')[role];m=blank();off=blank();rows=[];loss=[]
 for j in range(8):
  c=context(r,j,int(j>=4));source=copy.deepcopy(m)
  b=policy(c,role,m,g,visits=7-j)
  d=policy(c,role,off,g,visits=7-j,mode='off')
  loss.append([failures(b['log']),failures(d['log'])])
  opts=[l for l in b['log'] if l.get('decision')]
  if not opts:continue
  # All purchases plus a random, stratum-balanced near-boundary skip on blocks without a purchase.
  rng=random.Random(seed(r,j,'explore'));p=[l for l in opts if l['k']=='probe']
  if p:l=p[0]
  else:
   bins=sorted(set(bucket(l['decision']['x']) for l in opts));u=rng.choice(bins)
   items=[l for l in opts if bucket(l['decision']['x'])==u]
   l=rng.choices(items,[1/(1+abs(k['decision']['value'][2])*30) for k in items])[0]
  item=pair(c,role,source,g,b,l,7-j,'live')
  item['stratum']=bucket(item['x']);rows.append(item)
 return dict(r=r,role=role,rows=rows,loss=loss)
def hurdle(x,y,w):
 # Conditional positive and negative outcomes, tied reference. Full root mass=1.
 # Multinomial Newton updates + two regularized expected excess costs.
 D=x.shape[1];coef=[];pen=np.diag([1.]+[64.]*(D-1))
 for t in y.T:
  labels=np.c_[t>0,t<0].astype(float)
  b=np.zeros((2,D))
  for _ in range(10):
   odds=np.exp((x@b.T).clip(-30,30));p=odds/(1+odds.sum(1,keepdims=True))
   gradient=((p-labels)*w[:,None]).T@x+b@pen
   def h(i,j):return (x.T*(w*p[:,i]*((i==j)-p[:,j])))@x+(pen if i==j else 0.)
   b-=np.linalg.solve(np.block([[h(i,j) for j in range(2)] for i in range(2)]),gradient.ravel()).reshape(2,D)
  coef.extend(b)
  for m in labels.T:
   xt=x.T*(w*m)
   coef.append(np.linalg.solve(xt@x+pen,xt@(np.abs(t)-1)))
 return np.array(coef)
def fit_post(data):
 # All pairs on the 1,024 independent multi-tape roots + independent on-policy
 # rollouts. Estimate practice and extra information effects on identical budgets.
 pilot=gate()
 pre=[]
 for root in read('fork.json'):
  for v in root['pairs']:
   x=postX(v['x'],predict_net(pilot,v['x'],False)[2])
   for d,s,u,f,l in zip(v['now'],v['restore'],v['masked'],v['ask'],v['keep']):
    a,t,b,c,k=[sum(y==0 for n,y in z['trace']) for z in (d,s,u,f,l)]
    pre.append((x,a-t,t-b,b-c,a-k,k-c,1/(8*len(root['pairs']))))
 X0=np.stack([t[0] for t in pre]);Y0=np.array([t[1:6] for t in pre]);W0=np.array([t[6] for t in pre])
 rows=[]
 for i,z in enumerate(data):
  for u in z['rows']:
   rows.append((i,postX(u['x'],u['pilot']),u['now']-u['restore'],u['restore']-u['masked'],u['masked']-u['ask'],u['now']-u['keep'],u['keep']-u['ask'],1/len(z['rows']),u['stratum'],u['paid']))
 groups,X,H,R,I,J,K,w,cat,paid=map(np.asarray,zip(*rows));Y=np.column_stack([H,R,I,J,K])
 cv=np.zeros_like(Y,dtype=float);folds=[];direct=[];out=np.zeros(len(X))
 for j in range(4):
  test=groups//128==j
  A=np.vstack([X0,X[~test]]);B=np.vstack([Y0,Y[~test]])
  weights=np.r_[W0,w[~test]]
  beta=hurdle(A,B,weights)
  from net490 import components
  folds.append(beta.tolist())
  # Shared direct target across the two telescoping decompositions. D and F appear only once.
  Z=A.T*weights
  coef=np.linalg.solve(Z@A+np.diag([4.]+[128.]*(A.shape[1]-1)),Z@B[:,:3].sum(1))
  direct.append(coef.tolist());out[test]=X[test]@coef
  cv[test]=np.stack([components(beta,x)[0][0] for x in X[test]])
 # Root-independent stack: nonnegative weights with shrinkage to the null.
 U=np.c_[cv.sum(1)/2,out];target=H+R+I
 def loss(a,b):return float(w@((U@[a,b]-target)**2)+.5*((a-.35)**2+(b-.35)**2))
 score,a,b=min((loss(i/20,j/20),i/20,j/20) for i in range(21) for j in range(21-i))
 fitted=U@[a,b]
 def summary(mask):
  a=Y[mask,:3].sum(1);u=fitted[mask]
  return dict(n=len(a),practice=H[mask].sum(),reach=R[mask].sum(),interpret=I[mask].sum(),keep_price=J[mask].sum(),replan=K[mask].sum(),pred=u.sum(),total=a.sum(),err=((u-a)**2).sum(),zero=(a*a).sum())
 stats={str((int(k),int(h))):summary((cat==k)&(paid==h)) for k,h in set(zip(cat,paid))}
 stats['positive_oof']=summary(fitted>0)
 return dict(direct=direct,mix=[a,b],score=score,folds=folds,cv=stats)
if __name__=='__main__':
 assert not (D/'post.json').exists()
 with ProcessPoolExecutor(11) as ex:
  data=list(ex.map(calibration_job,[(r,dict.fromkeys(roles)) for r in roots('pilot')]))
  put('pilot_train.json',data);put('pilot.json',fit_cal(data));print('pilot ready',time.ctime())
  data=[]
  for u in ex.map(sample,roots('onpolicy')):
   data.append(u)
   if len(data)%64==0:print(len(data),time.ctime(),flush=True)
  put('onpolicy.json',data)
 result=fit_post(data);put('post.json',result);print(result['cv'])
