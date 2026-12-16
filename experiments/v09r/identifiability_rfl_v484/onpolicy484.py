"""Price only the incumbent planner's nominated inquiry. Intervene on matched continuations."""
from calibrate484 import *
from fork484 import pair,failures
from net484 import postX,bucket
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
 # One weight per stream. Two losses: same decision paired block, policy return
 # (the latter only on actual purchases). Root-level out-of-fold predictions.
 x=[];y=[];w=[];groups=[];paid=[];categories=[]
 for j,d in enumerate(data):
  a=d['rows'];claimed=[]
  for u in a:
   z=postX(u['x'],u['pilot']);x.append(z);y.append(u['now']-u['ask'])
   w.append(1/len(a));groups.append(j);paid.append(u['paid']);categories.append(u['stratum'])
   if u['paid']:claimed.append(z)
  if claimed:
   x.append(np.mean(claimed,0));y.append(sum(b-a for a,b in d['loss'])/len(claimed))
   w.append(1.);groups.append(j);paid.append(2);categories.append(3)
 X,Y,W,G,K,S=map(np.asarray,(x,y,w,groups,paid,categories))
 folds=[];cv=np.empty(len(Y))
 for k in range(4):
  test=G//128==k;wt=W*(~test)
  beta=np.linalg.solve((X.T*wt)@X+np.eye(X.shape[1])*64,X.T@(wt*Y))
  cv[test]=X[test]@beta;folds.append(beta.tolist())
 results={}
 for h in range(4):
  for p in range(3):
   i=(K==p)&(S==h)
   if i.any():results[str((h,p))]=[int(i.sum()),float(Y[i].mean()),float(cv[i].mean()),float(((Y[i]-cv[i])**2).mean()),float((Y[i]**2).mean()),int((cv[i]>0).sum())]
 return dict(folds=folds,cv=results)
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
