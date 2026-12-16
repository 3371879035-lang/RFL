"""Price only the incumbent planner's nominated inquiry. Intervene on matched continuations."""
from calibrate485 import *
from fork485 import pair,failures
from net485 import postX,bucket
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
def fit_post(data):
 # All pairs on the 1,024 independent multi-tape roots + independent on-policy
 # rollouts. Estimate practice and extra information effects on identical budgets.
 pilot=gate()
 pre=[]
 for root in read('fork.json'):
  for v in root['pairs']:
   def loss(k):return np.mean([sum(y==0 for n,y in u['trace']) for u in v[k]])
   a,b,c=[loss(k) for k in ['now','masked','ask']]
   pre.append((postX(v['x'],predict_net(pilot,v['x'],False)[2]),a-b,b-c,1/len(root['pairs'])))
 X0=np.stack([t[0] for t in pre]);Y0=np.array([t[1:3] for t in pre]);W0=np.array([t[3] for t in pre])
 rows=[]
 for i,z in enumerate(data):
  for u in z['rows']:
   rows.append((i,postX(u['x'],u['pilot']),u['now']-u['masked'],u['masked']-u['ask'],1/len(z['rows']),u['stratum'],u['paid']))
 groups,X,H,I,w,cat,paid=map(np.asarray,zip(*rows));Y=np.column_stack([H,I])
 cv=np.zeros_like(Y,dtype=float);folds=[]
 for j in range(4):
  test=groups//128==j
  A=np.vstack([X0,X[~test]]);B=np.vstack([Y0,Y[~test]])
  weights=np.r_[W0,w[~test]]
  # Retain rare severe losses; ridge with a weak intercept penalty.
  P=(A.T*weights)@A+np.diag([1.]+[32.]*(A.shape[1]-1))
  beta=np.linalg.solve(P,(A.T*weights)@B)
  folds.append(beta.T.tolist());cv[test]=X[test]@beta
 def summary(mask):
  a=Y[mask].sum(1);u=cv[mask].sum(1)
  return dict(n=len(a),practice=H[mask].sum(),interpret=I[mask].sum(),pred=u.sum(),total=a.sum(),err=((u-a)**2).sum(),zero=(a*a).sum())
 stats={str((int(k),int(h))):summary((cat==k)&(paid==h)) for k,h in set(zip(cat,paid))}
 stats['positive_oof']=summary(cv.sum(1)>0)
 return dict(folds=folds,cv=stats)
if __name__=='__main__':
 assert not (D/'post.json').exists()
 with ProcessPoolExecutor(14) as ex:
  data=list(ex.map(calibration_job,[(r,dict.fromkeys(roles)) for r in roots('pilot')]))
  put('pilot_train.json',data);put('pilot.json',fit_cal(data));print('pilot ready',time.ctime())
  data=[]
  for u in ex.map(sample,roots('onpolicy')):
   data.append(u)
   if len(data)%64==0:print(len(data),time.ctime(),flush=True)
  put('onpolicy.json',data)
 result=fit_post(data);put('post.json',result);print(result['cv'])
