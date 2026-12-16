"""Independent v491 re-count: deliberately no policy, torch, or simulator imports."""
import json,sys,math,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.stats import t
from scipy.optimize import minimize
from detect491 import detect
import switchaudit491 as sa
import horizonaudit491 as ha
import factor_audit491 as factorial_audit
def cf_report(records,exposures):
 return factorial_audit.audit_cf(records,exposures,digest,check_value,paired)
def new_diagnosis(z):
 def rows():
  for a in z:
   c=a['check'];e=c['observed']['summary']
   yield a['r'],[(c,round(256*e[3]),e[2],c['after']['i'])]
 return factorial_audit.diagnostic(rows())
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/(f+'.json')).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def verify(k):
 a=read(k)
 for f,h in a['files'].items():assert sha(f)==h,f
 return a['ns']
def paired(items,k):
 a=np.asarray(items,float).reshape(-1,2);n=len(a);m=int((a[:,1]>0).sum());p=l=u=sd=None
 if m:
  p=float(a[:,0].sum()/a[:,1].sum())
  if m>1:
   sd=float((a[:,0]-p*a[:,1]).std(ddof=1)/a[:,1].mean());w=float(t.ppf(1-.025/k,n-1))*sd/math.sqrt(n);l=p-w;u=p+w
 return dict(point=p,lower=l,upper=u,clusters=n,support=m,sd=sd,den=float(a[:,1].sum()),num=float(a[:,0].sum()))
def mean_ci(y,k):return paired([(a,1) for a in y],k)

def checkcal():
 roles=['rfl','ordinary','scalar'];cl=['deploy','probe','transfer','once'];rs=read('manifest')['cal'];train=[];g=None
 for j in range(3):
  z=read('live'+str(j));assert [x['r'] for x in z]==rs[[0,96,576][j]:[96,576,960][j]]
  for x in z:
   assert x['costs']==[12288]*3
   for role,rows in zip(roles,x['arms']): 
    for l in rows:
     p=l['raw']
     if g:
      a,b,c=g[role][l['cl']];s=min(.9999,max(.0001,p));p=1/(1+math.exp(-a-(b if s<.5 else c)*math.log(s/(1-s))))
     assert abs(p-l['prob'])<1e-6 and l['left']>=256
  if j==2:return {role:calstats([l for x in z for l in x['arms'][i]]) for i,role in enumerate(roles)}
  train+=z;g=read(['linear0','linear'][j])
  for i,role in enumerate(roles):
   obs=[l for x in train for l in x['arms'][i]];idx=np.array([cl.index(l['cl']) for l in obs])
   x=np.array([l['raw'] for l in obs]).clip(.0001,.9999);x=np.log(x/(1-x));y=np.array([l['y'][2] for l in obs])
   for k,label in enumerate(cl):
    use=idx==k;X=np.c_[np.ones(use.sum()),x[use].clip(max=0),x[use].clip(min=0)];v=y[use]
    w=np.array(g[role][label]);p=1/(1+np.exp(-(X@w)))
    gradient=X.T@(2*(p-v)*p*(1-p))+6*(w-[0,1,1])+4*(w[1]-w[2])*np.array([0,1,-1])
    assert np.max(abs(w-np.clip(w-gradient,[-3,.25,.25],[3,2,2])))<.001,(w,gradient)
def verify_rh(m):
 data=read('rh_examples');params=read('rh');ans={}
 assert [v[0] for v in data]==m['reprice']
 ans['steps']=sum(n+sum(a[0] for g in grades for a in g) for r,n,rows,grades in data)
 for h,role in enumerate(('rfl','ordinary')):
  rows0=[[],[],[]]
  for r,n,rows,grades in data:
   for arm,t,i,j,up,dn,b,prev in rows:
    if arm!=h:continue
    assert len(grades[i])==len(grades[j])==8
    for a,z in zip(grades[i],grades[j]):
     if j!=i:rows0[a[-1]].append([dn if a[-1] else up,a[-1]!=z[-1],t])
     rows0[2].append([b,z[1],prev])
  ans[role]={}
  for label,data0,weight in zip(('rescue','harm','no_back'),rows0,params[role]):
   u,y,t=np.asarray(data0).T;p=u.clip(.0001,.9999)
   x=np.stack([np.ones(len(y)),np.log(p/(1-p)),t],axis=1)
   z=1/(1+np.exp(-(x@weight)))
   grad=x.T@(z-y)+40*(np.array(weight)-[0,1,0])
   assert np.max(abs(grad))<1e-5
   ans[role][label]=dict(count=len(y),actual=y.mean(),raw=u.mean(),adjusted=z.mean(),brier=((y-z)**2).mean())
 return ans
def read_pairs(z):
 X=[];Y=[];ID=[]
 for i,row in enumerate(z):
  # v491 audit correction: at most a single, a compound and one logged earlier-exit alternative.
  batch=row['pairs']
  assert 1<=len(batch)<=3
  assert len({tuple(b['ask'][0]['initial']) for b in batch})==len(batch)
  if len(batch)==3:
   assert sorted(b['x'][11] for b in batch)==[0,1,1]
   assert batch[2]['x'][-24]==1 and 0<=batch[2]['ask'][0]['initial'][9]<8
  b0=row['pairs'][0];tapes={}
  assert b0['e']==min(row['eligible'],key=lambda h:(h-row['planned'])%8)
  for b in row['pairs']:
   assert len(b['keep'])==len(b['restore'])==len(b['masked'])==8
   assert b['pre']==b0['pre'] and b['now']==b0['now'] and b['left']==b0['left'] and len(b['ask'])==len(b['now'])==8
   sims=[]
   for j,(a,c) in enumerate(zip(b['now'],b['ask'])):
    assert all(sum(r[0] for r in u['trace'])==b['left'] for u in (a,c)) and a['initial']!=c['initial']
    mask=b['masked'][j]
    assert mask['trace'][0]==c['trace'][0] and mask['initial']==c['initial'] and sum(n for n,y in mask['trace'])==b['left']
    rest=b['restore'][j]
    assert rest['trace'][0]==c['trace'][0] and rest['initial']==c['initial'] and sum(n for n,y in rest['trace'])==b['left']
    held=b['keep'][j]
    assert held['initial']==c['initial'] and held['trace'][0]==c['trace'][0] and sum(k[0] for k in held['trace'])==b['left']
    for program in (a,c,mask,rest,held):
     key=(j,tuple(program['final']))
     assert len(program['grade'])==4 and tapes.setdefault(key,program['grade'])==program['grade']
    now,ask=[[int(k==0) for n,k in u['trace']] for u in (a,c)]
    dif=sum(t[1]-w[1] for t,w in zip(c['grade'],a['grade']))/4
    sims.append([np.sign(dif),sum(now)-sum(ask),dif])
   X.append(b['x']);Y.append(sims);ID.append(i)
  assert row['physical']==12288+8*b0['left']*(4*len(row['pairs'])+1)+sum(n for scores in tapes.values() for n,k in scores)
 return np.array(X),np.array(Y),np.array(ID)
def audit_net(m):
 global G
 data=read('fork');assert [z['r'] for z in data]==m['fork']
 x,y,g=read_pairs(data);G=read('direct')
 center=x.mean(0);sd=x.std(0).clip(.02)
 def design(x):return np.c_[np.ones(len(x)),((x-center)/sd).clip(-4,4)]
 X=design(x);rng=np.random.default_rng(491);B=[]
 refcal=[]
 for _ in range(48):
  mult=np.bincount(rng.integers(1024,size=1024),minlength=1024)[g]
  labels=y[np.arange(len(y))[:,None],rng.integers(8,size=(1024,8))[g]]
  def regress(weight):
   M=[]
   for k in range(3):
    for category in (1,-1,0):
     mask=labels[:,:,0]==category
     w=mask.mean(1) if k else np.ones(len(y))
     target=(mask*labels[:,:,k]).mean(1) if k else mask.mean(1)
     R=np.diag([64.]+[160.]*(X.shape[1]-1));M.append(np.linalg.solve((X.T*(weight*w))@X+R,X.T@(weight*target)))
   for outcome in (1,2):
    M.append(np.linalg.solve((X.T*weight)@X+R,X.T@(weight*labels[:,:,outcome].mean(1))))
   return np.array(M)
  B.append(regress(mult))
  h=np.zeros((len(x),11))
  for group in range(4):
   valid=(g>=256*group)&(g<256*(group+1))
   h[valid]=X[valid]@regress(mult*(~valid)).T
  p=h[:,:3].clip(0);p=p/p.sum(1,keepdims=True).clip(1e-12)
  cal=[]
  for j in (1,2):
   score=h[:,8+j]
   cal.append([0.,(.2+np.sum(mult*score*labels[:,:,j].mean(1)))/(.2+np.sum(mult*score**2))])
  refcal.append(cal)
 B=np.array(B);assert np.allclose(G['B'],B) and np.allclose(G['center'],center) and np.allclose(G['sd'],sd) and np.allclose(refcal,G['cal'])
 G.update(B=B,center=center,sd=sd,cal=np.array(refcal))
 seq=read('strategy');assert [u['r'] for u in seq]==m['strategy']
 # Rebuild stream-weighted normal equations as a single weighted least squares problem.
 h=G['policy'];ctr=x.mean(0);dev=x.std(0).clip(.04)
 def feature(a):return np.r_[1.,np.clip((a-ctr)/dev,-3,3)]
 XX=[feature(a) for a in x];Y0=list(y[:,:,1].mean(1))
 wt=list(1/(len(data)*np.bincount(g)[g]))
 dif=cnt=used=effect=0
 for u in seq:
  assert len(u['blocks'])==8
  zz=[];changes=[];saving=0
  for direct,b,alt,row in u['blocks']:
   for trace in (direct,b,alt):assert sum(n for n,k in trace)==1536
   fn=lambda q:sum(k==0 for n,k in q)
   saving+=fn(direct)-fn(b)
   if row:
    zz.append(feature(row['x']));changes.append(fn(alt)-fn(b))
   else:assert alt==b
  if not zz:continue
  n=len(zz);used+=1;cnt+=n;dif+=sum(changes);effect+=saving
  XX.extend(zz+[np.mean(zz,0)]);Y0.extend(changes+[saving/n]);wt.extend([1/(n*len(seq))]*n+[1/len(seq)])
 F=np.array(XX);W=np.array(wt)/3
 sol=np.linalg.solve(F.T@(W[:,None]*F)+np.diag([.06]+[.5]*(F.shape[1]-1)),F.T@(W*Y0))
 assert np.allclose(sol,h['weights']) and np.allclose(h['sd'],dev) and np.allclose(h['center'],ctr)
 assert h['support']==[used,cnt,dif,effect]
 cv=recalibrate(m)
 val=read('netval');assert [z['r'] for z in val]==m['netval']
 X,Y,ids=read_pairs(val);P=np.array([check_value(b) for z in val for b in z['pairs']]);t=Y[:,:,1].mean(1);err=(P-t)**2
 pred=np.array([b['value'] for z in val for b in z['pairs']]);classes=[1,-1,0]
 onehot=(Y[:,:,0,None]==classes).astype(float);freq=(y[:,:,0,None]==classes).mean((0,1))
 cls=dict(count=onehot.sum((0,1)).tolist(),pred=pred[:,5:8].mean(0).tolist(),brier=float(((onehot-pred[:,None,5:8])**2).sum(-1).mean()),freq=float(((onehot-freq)**2).sum(-1).mean()))
 D=[(float((t*t-err)[ids==i].sum()),int((ids==i).sum())) for i in range(len(val))]
 by={}
 for k in (0,1):
  mask=X[:,11]==k
  if mask.any():by[str(k)]=dict(n=int(mask.sum()),mean=P[mask].mean(),truth=t[mask].mean(),escape=Y[mask,:,2].mean(),bought=int(sum(pred[mask,2]>0)))
 trio={}
 for name,z in [('fit',data),('validation',val)]:
  summary=Counter()
  for root in z:
   for b in root['pairs']:
    a,p0,m1,f,held=[sum(r==0 for s in b[k] for n,r in s['trace']) for k in ('now','restore','masked','ask','keep')]
    summary['n']+=8;summary['practice']+=a-p0;summary['reach']+=p0-m1;summary['interpret']+=m1-f;summary['keep_price']+=a-held;summary['replan']+=held-f
    if name=='validation' and b['value'][2]>0:
     summary['selected']+=8;summary['selected_practice']+=a-p0;summary['selected_reach']+=p0-m1;summary['selected_interpret']+=m1-f;summary['selected_keep_price']+=a-held;summary['selected_replan']+=held-f
  trio[name]=summary
 return dict(forks=trio,cv=cv,training_levels=h['support'],point_only_mse=float(((pred[:,0]-t)**2).mean()),slope=float(np.polyfit(P,t,1)[0]) if P.std()>0 else 0.,train_streams=len(data),train_counts=[len(x),len(x)],calibration_folds=4,train_cost=sum(z['physical'] for z in data),validation=len(Y),reps=8,rotated_train=sum(b['planned']!=b['pairs'][0]['e'] for b in data),rotated_validation=sum(b['planned']!=b['pairs'][0]['e'] for b in val),mse=float(err.mean()),zero=float((t*t).mean()),gain=paired(D,12),mean=float(P.mean()),target=float(t.mean()),classes=cls,by=by,cal=G['cal'].mean(0).tolist(),cal_sd=G['cal'].std(0).tolist(),bags=len(B))
def band(x):
 return 0 if x[-2] else (1 if x[-1] else 2)
def cov(x,q):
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
def recalibrate(m):
 data=read('onpolicy');assert [u['r'] for u in data]==m['onpolicy']
 pilot=read('pilot_train');assert [u['r'] for u in pilot]==m['pilot'] and all(u['costs']==[12288]*3 for u in pilot)
 rows=[]
 for j,z in enumerate(data):
  assert len(z['loss'])==8 and len(set(u['e'] for u in z['rows']))==len(z['rows'])
  for u in z['rows']:
   q=check_value(u,False);s=band(u['x']);assert u['stratum']==s and u['paid']==int(q>0)
   assert u['trace'][1][0]==u['trace'][2][0]==u['trace'][3][0]==u['trace'][4][0]
   for i,b in enumerate(u['trace']):
    assert sum(t for t,k in b)==u['left'] and sum(k==0 for t,k in b)==u[['now','ask','masked','restore','keep'][i]]
   rows.append((j,cov(u['x'],q),u['now']-u['restore'],u['restore']-u['masked'],u['masked']-u['ask'],u['now']-u['keep'],u['keep']-u['ask'],1/len(z['rows']),s,u['paid']))
 roots,X,H,R,I,J,K,W,S,P=map(np.asarray,zip(*rows));out=read('post');co=[];cv=np.zeros((len(H),5))
 base=read('fork');x0=[];y0=[];w0=[]
 for u in base:
  for b in u['pairs']:
   x=np.array(b['x']);h=G['policy'];q=np.r_[1.,((x-h['center'])/h['sd']).clip(-3,3)]@h['weights']
   fe=cov(x,q)
   for tape in range(8):
    x0.append(fe);w0.append(1/(8*len(u['pairs'])))
    a,v,t,f,k=[sum(r==0 for n,r in b[k][tape]['trace']) for k in ('now','restore','masked','ask','keep')]
    y0.append([a-v,v-t,t-f,a-k,k-f])
 for j in range(4):
  i=roots//128!=j;U=np.vstack([x0,X[i]]);Y=np.vstack([y0,np.column_stack([H[i],R[i],I[i],J[i],K[i]])])
  w=np.r_[w0,W[i]];coef=np.array(out['folds'][j]).reshape(5,4,-1)
  # Independent score equations, not the implementation's iterations
  penalty=np.r_[1.,np.full(U.shape[1]-1,64.)]
  if j==0:direct=np.zeros(len(H))
  d=np.asarray(out['direct'][j])
  assert np.max(np.abs(U.T@(w*(U@d-Y[:,:3].sum(1)))+np.r_[4.,np.full(len(d)-1,128.)]*d))<1e-6
  direct[~i]=X[~i]@d
  for model,t in zip(coef,Y.T):
   odds=np.exp((U@model[:2].T).clip(-30,30));probs=odds/(1+odds.sum(1)[:,None])
   for k,mask in enumerate((t>0,t<0)):
    grad=U.T@(w*(probs[:,k]-mask))+penalty*model[k]
    assert abs(grad).max()<1e-5,grad
    e=U.T@(w*mask*(U@model[k+2]-np.abs(t)+1))+penalty*model[k+2]
    assert abs(e).max()<1e-5,e
  logits=(X[~i]@coef.reshape(20,-1).T).reshape(-1,5,4)
  o=np.exp(logits[:,:,:2].clip(-30,30));u=o*(1+logits[:,:,2:].clip(0))
  cv[~i]=(u[:,:,0]-u[:,:,1])/(1+o.sum(-1))
 def criterion(a,b):
  d=cv.sum(1)*a/2+b*direct-H-R-I
  return float(W@(d*d)+.5*((a-.35)**2+(b-.35)**2))
 loss,a,b=min((criterion(i/20,j/20),i/20,j/20) for i in range(21) for j in range(21-i))
 assert abs(loss-out['score'])<1e-6 and out['mix']==[a,b]
 forecast=cv.sum(1)*a/2+b*direct
 G['mix']=(a,b);G['net_direct']=np.asarray(out['direct'])
 for k in [*set(zip(S.tolist(),P.tolist())),None]:
  i=(S==k[0])&(P==k[1]) if k else forecast>0
  est=forecast[i];obs=(H+R+I)[i];d=out['cv'][str(k) if k else 'positive_oof']
  assert np.allclose([d[j] for j in ['n','practice','reach','interpret','keep_price','replan','pred','total','err','zero']],[i.sum(),H[i].sum(),R[i].sum(),I[i].sum(),J[i].sum(),K[i].sum(),est.sum(),obs.sum(),((est-obs)**2).sum(),(obs**2).sum()])
 G['adjust']=np.array(out['folds'])
 prices=read('quotation');assert [z['r'] for z in prices]==m['inq']
 U=[];w=[];target=[]
 for z in prices:
  for u in z['rows']:
   val=check_value(u)
   assert int(val>0)==u['paid']
   assert u['trace'][1][0]==u['trace'][2][0]==u['trace'][3][0]==u['trace'][4][0]
   for t,k in zip(u['trace'],('now','ask','masked','restore','keep')):
    assert sum(a for a,b in t)==u['left'] and sum(b==0 for a,b in t)==u[k]
   U.append([1,val,u['x'][11],val*u['x'][11],u['x'][-33]]);w.append(1/len(z['rows']));target.append(u['now']-u['ask'])
 G['quote']=ha.pricing(prices)
 return out['cv']
def check_value(b,adjust=True):
 x=np.array(b['x']);z=G['B']@np.r_[1.,((x-G['center'])/G['sd']).clip(-4,4)]
 p=z[:,:3].clip(0);p/=p.sum(1,keepdims=True).clip(1e-12)
 c=G['cal'];raw=c[:,0,0]+c[:,0,1]*z[:,9];esc=c[:,1,0]+c[:,1,1]*z[:,10]
 mu=raw.mean();h=G['policy']
 joint=np.full(len(raw),np.r_[1.,((x-h['center'])/h['sd']).clip(-3,3)]@h['weights'])
 if 'pilot' in b:assert abs(b['pilot']-joint[0])<1e-9
 split=[]
 if adjust:
  score=(G['adjust']@cov(x,joint[0])).reshape(4,5,4)
  odds=np.exp(score[:,:,:2].clip(-30,30));denom=1+odds.sum(-1)
  prob=odds/denom[:,:,None];sizes=1+score[:,:,2:].clip(0)
  terms=prob*sizes;vec=terms[:,:,0]-terms[:,:,1]
  a,d=G['mix'];joint=a*vec.sum(1)/2+d*(G['net_direct']@cov(x,joint[0]));split=[*prob.mean(0).flatten(),*sizes.mean(0).flatten(),*vec.mean(0)]
  if 'quote' in G:
   params=G['quote'];offset=np.dot(params['offset'],ha.dp(x,vec[:,0].mean()))
   split[-5]+=offset;split[-2]+=offset
   base_weight,part=params['stack'];joint=base_weight*joint+part*(offset+vec[:,:3].sum(1))
 assert np.allclose([mu,raw.std(),joint.mean(),esc.mean(),esc.std(),*p.mean(0),*z[:,3:9].mean(0),joint.std(),(joint>0).mean(),*split],b['value'])
 return float(joint.mean())
def check_actions(ids):
 data=read('action_pairs');assert [z['r'] for z in data]==ids
 rows=defaultdict(list);steps=0
 for ix,z in enumerate(data):
  assert len(z['episodes'])==3
  for ep in z['episodes']:
   assert ep['roles']==['rfl','ordinary'] and len(set(map(tuple,ep['actions'])))==len(ep['grades'])
   steps+=2*1536+sum(a for v in ep['grades'] for a,b in v)
   for name,source,role,i,j,x in ep['pairs']:
    assert i!=j and role in ep['roles'] and (source=='historical')==(name=='reuse')
    a=ep['grades'][i];b=ep['grades'][j];assert len(a)==len(b)==6
    y=[sum(u[1]<v[1] for u,v in zip(a,b))/6,sum(u[1]>v[1] for u,v in zip(a,b))/6]
    rows[name].append([ix,x,y,source])
 stats=dict(physical=steps)
 for task in ('reuse','revise'):
  roots,cols,y,src=zip(*rows[task]);X=np.array(cols);y=np.array(y)
  train=np.array(roots)<512;cal=(np.array(roots)<640)&~train;val=~(cal|train)
  beta,c=sa.heads()[task]
  err=X[train].T@(X[train]@beta.T-y[train])
  assert np.max(abs(err+np.r_[.5,np.full(len(err)-1,8)][:,None]*beta.T))<1e-5
  for k in range(2):
   u=np.column_stack([np.ones(sum(cal)),X[cal]@beta[k]])
   assert abs(u.T@(u@c[k]-y[cal,k])+[2*c[k,0],.25*(c[k,1]-1)]).max()<1e-6
  pr=(c[:,0]+(X[val]@beta.T)*c[:,1]).clip(0,1)
  net=pr[:,0]-pr[:,1];truth=y[val,0]-y[val,1]
  selected=net>0
  stats[task]=dict(train=int(train.sum()),calibration=int(cal.sum()),validation=len(net),source=dict(Counter(src)),
   pred=pr.mean(0).tolist(),truth=y[val].mean(0).tolist(),mse=((net-truth)**2).mean(),zero=(truth**2).mean(),
   positive=int(selected.sum()),expected=net[selected].sum(),observed=truth[selected].sum(),success_cases=int(X[val,1].sum()))
 return stats
def bids(d):
 route=d.get('routing')
 if not route:return
 q=max(route['bids'],key=lambda r:r[4]);i,j,x,score,ok=d['switch']
 assert i==route['ref'] and j==q[0] and route['winner']==q[2] and x[2]==q[1]
 assert route['pick']==(j if ok else i) and abs(score-q[4])<1e-9
 assert len(route['bids'])==len(route['outcomes'])
 for (idx,name,source,p,v),y in zip(route['bids'],route['outcomes']):
  assert idx!=i and max(p)<=1 and min(p)>=0 and p==y[1:3]
  assert abs(v-(y[0] if p[0]>=p[1] else min(0,y[0])))<1e-8
  if idx==j:assert np.allclose(ha.eval_bid(name,x[3:])[1],y)
def verify_trial(a):
 c=a['check'];p=c['proposal'];q=c['before'];z=c['after']
 assert c['tape']==13 and c['paid']==bool(p and check_value(p)>0)
 assert c['i']==(p['candidate'] if c['paid'] else q['i'])
 ev=c['diagnostic'];obs=c['observed']
 if ev:
  assert a['menu'][c['i']][9]>=0
  assert bool(obs.get('censored'))==(ev['first']<0)==(ev['status']=='unreached')
  if ev['first']<0:assert 'repair_observed' not in obs
  elif ev['goal']!=None:assert obs['repair_observed']==int((ev['class_at'] if ev['typ'] is not None else ev['at'])<0)
 assert 0<c['observed']['summary'][3]<=1
 for d in (q,z):
  sa.switch_test(d['switch'],d['i']);bids(d)
  assert d['i']==np.argmin(d['risk']) and a['menu'][d['i']]==d['q']
 return c
def check_recovery(data):
 n=Counter();fired=[];resolved=[]
 for z in data:
  check=z['check'];ev=check['diagnostic'];h=z['recovery'];i=check['i']
  assert bool(h)==bool(ev and ev['first']<0)
  if not h:continue
  n['typed']+=int(ev['typ'] is not None)
  n['inactive']+=1;old,new=check['observed']['belief']
  assert old[1:]==new[1:] and old[0]>=new[0]
  active=used=lift=hit=False
  for j,row in enumerate(h):
   assert row['t']==21+2*j
   n['parent_episodes']+=1;n['steps']+=row['n']+row['trial'];n['fail']+=row['failed']
   k,t,a,b,c,dt,early=row['e'];assert early==(0<=t<dt);assert k==i and b[1:]==c[1:]
   active|=early;n['too_late']+=int(dt>=0 and t>=dt);n['absent']+=int(dt<0)
   if not early:assert row['pick']!=i
   for key,q,best in [('offer','pick','best'),('control_offer','control','other')]:
    p=row[key];assert row[q]==(p['candidate'] if p and check_value(p)>0 else row[best])
   for ix,q,di,values,frame in row['rebound']:
    n['adaptive_options']+=1
    assert q[:7]==z['menu'][i][:7] and q[9]==z['menu'][i][9] and 0<=frame<dt
    assert all(0<=p<=1 for p in values)
    if row['pick']==ix:
     n['adaptive_used']+=1
     if 0<=row['diag']['first']<dt:
      n['adaptive_early']+=1;n['adaptive_resolved']+=int(row['diag']['class_at']<0)
   if row['pick']!=i or not early:continue
   used=True;lift|=row['control']!=i
   assert row['diag']['typ']==ev['typ'] and ev['typ'] is not None
   n['actual_late']+=int(row['diag']['first']>=dt)
   if 0<=row['diag']['first']<dt:
    hit=True;fired.append(z['r'])
    if row['diag']['class_at']<0:resolved.append(z['r'])
    n['escape']+=row['escape']
  n['reidentified']+=active;n['used']+=used;n['induced']+=lift;n['verified']+=hit
 return dict(counts=n,activated=fired,resolved=resolved)
def chain():
 factor=[]; prior=read('retrieval')['rfl']['frequency']
 seq=read('admission');data=read('challenge');g=read('cg');m=read('manifest')
 assert [a['r'] for a in seq]==m['challenge'][:len(seq)]
 for a in seq:
  if 'first' in a:
   z=a['observed'];assert a['ok']==bool(a['first'][0]>=0 and not z['y'][2] and z['at']<0 and z['n']>a['site'][0]+8)
  else:assert not a['ok'] and (not a['site'] or a['entry']['y'][2])
 assert [a['r'] for a in seq if a['ok']][:256]==[a['r'] for a in data]==[a['r'] for a in g]
 counts=Counter();rr=defaultdict(set);modes=defaultdict(Counter);rank=[];tests=defaultdict(list);null=defaultdict(Counter)
 for a,w in zip(data,g):
  r=a['r'];m0=modes[str(w['mode'])];m0['roots']+=1
  c=verify_trial(a);assert c['after']['q']==a['deploy']
  counts['offered']+=int(c['target'] is not None)
  counts['asked']+=c['paid'];counts['targeted']+=int(c['paid'] and c['i']==c['target'])
  counts['taken']+=int(c['paid'] and c['after']['i']==c['i'])
  counts['changed']+=int(c['before']['i']!=c['after']['i'])
  counts['target_adopt']+=int(c['paid'] and c['after']['i']==c['i']==c['target'])
  if c['paid'] and c['diagnostic']:
   ev=c['diagnostic'];counts['check_'+ev['status']]+=1
   if ev['pred']:
    counts['check_predicted']+=1;counts['check_p']+=ev['pred'][0]
    counts['reacherr']+=(ev['pred'][0]-int(ev['first']>=0))**2
    if ev['first']>=0:counts['fixerr']+=(ev['pred'][1]-int(ev['at']<0))**2
  counts['verification_steps']+=int(c['observed']['summary'][3]*256)
  counts['verification_fail']+=1-c['observed']['summary'][2]
  opts=a['all'];n=len(opts);ids=set(a['kept']);choice=a['choice']
  assert len(ids)<=128 and all(0<=j<n for j in ids)
  assert (choice==-1 and a['deploy'] not in opts) or (choice in ids and a['deploy']==opts[choice])
  assert len(w['rows'])==4 and len(set(map(tuple,opts)))==n
  counts['all']+=n;counts['kept']+=len(ids);counts['selected']+=choice>=0
  num=den=0;deltas=Counter()
  for b in w['rows']:
   O,A=b['O'],b['A'];t=b['ot'];ok=not O['y'][2] and t>=0 and not A['y'][2] and b['da']>=0 and b['at']<0 and A['n']>t+8
   assert ok==b['fix'] and b['tested']==(n if ok else 0)
   if a['kept']:
    predicted=a['factors'][a['kept'][0]]
    actual=b['outcomes'];assert len(predicted)==5 and actual[4]==int(all(actual[:4])) and int(ok)==actual[0]
    factor.append([predicted,actual])
   if not ok:continue
   counts['replicated']+=1;m0['replicated']+=1;rr['replicated'].add(r);counts['evals']+=n
   hits=set()
   for j,by,bo,ua,ub,away,avoid in b['wins']:
    assert 0<=j<n
    for k,yes in [('all',True),('kept',j in ids),('selected',j==choice),('prior',opts[j]==c['before']['q']),('target',c['target']!=None and opts[j]==a['menu'][c['target']]),('checked',opts[j]==a['menu'][c['i']]),('legacy',len(opts[j])==10),('resource',len(opts[j])==13)]:
     if not yes:continue
     hits.add(k+'_win')
     if not by and min(ua,ub)>=0:hits.add(k+('_strict' if bo>=0 else '_conditional'))
     if by and away and avoid and 0<=bo<t and 0<=ua<t:hits.add(k+'_prevention')
   for k in (9,32,128):
    top=set(a['kept'][:k]);K=len(top)
    for suffix,good in [('win',[v[0] for v in b['wins']]),('strict',[v[0] for v in b['wins'] if not v[1] and min(v[2:5])>=0])]:
     key=str(k)+'_'+suffix
     expected=1-math.comb(n-len(good),K)/math.comb(n,K)
     actual=int(bool(top.intersection(good)))
     null[key]['hit']+=actual;null[key]['random']+=expected
     deltas[key]+=actual-expected
   if 'kept_strict' in hits:
    counts['picked_strict' if 'selected_strict' in hits else 'picked_wrong_ab' if choice>=0 else 'picked_outside']+=1
   for h in hits:counts[h]+=1;m0[h]+=1;rr[h].add(r)
   num+=int('kept_win' in hits);den+=int('all_win' in hits)
  rank.append((num,den))
  for k in (9,32,128):
   for suffix in ('win','strict'):
    key=str(k)+'_'+suffix
    tests[key].append((deltas[key],den))
 for k in tests:null[k]['advantage']=paired(tests[k],6)
 p,y=np.asarray(factor).transpose(1,0,2)
 stats=dict(n=len(y),freq=prior,actual=y.mean(0).tolist(),predicted=p.mean(0).tolist(),brier=((p-y)**2).mean(0).tolist(),ref=((y-prior)**2).mean(0).tolist())
 return dict(timing=new_diagnosis(data),recovery=check_recovery(data),factors=stats,screened=len(seq),eligible=sum(z['ok'] for z in seq),n=len(data),counts=dict(counts),by_mode=dict(modes),top=dict(null),roots={k:len(v) for k,v in rr.items()},strict_ids=sorted(rr['selected_strict']),retention=paired(rank,4))
def online(z,grades,soft=False):
 contrasts=[];stats=Counter();by={};practice=[];reach=[];interpret=[]
 for stream,y in zip(z,grades):
  probes=[(j,b,l) for j,b in (enumerate(stream['soft'][:5],2) if soft else enumerate(stream['arms'][0])) for l in b['log'] if l['k']=='probe']
  assert len(probes)==len(set(j for j,b,l in probes))==len(y['cf']);d=0
  for (j,b,l),u in zip(probes,y['cf']):
   assert l['t']==u['t'] and j==u['e'] and l['decision']['value']==u['value'] and u['paid'] and u['left']==l['left']
   assert digest([w for w in b['log'] if w['t']<l['t']])==u['pre']
   assert u['trace'][1]==[[w['n'],w['y'][2] if w['y'] else None] for w in b['log'] if w['t']>=l['t']]
   assert u['trace'][1][0]==u['trace'][2][0]==u['trace'][3][0]==u['trace'][4][0] and len(u['trace'])==5
   for branch,key in zip(u['trace'],['now','ask','masked','restore','keep']):
    assert sum(n for n,r in branch)==u['left'] and sum(r==0 for n,r in branch)==u[key]
   val=u['now']-u['ask'];d+=val;stats['pred']+=check_value(u)
   support=np.asarray(u['x'][-19:-11]).reshape(2,4)[:,:3].max(axis=0);channel=('aligned','conflict','drift')[int(support.argmax())] if support.max()>0 else 'unknown'
   for name in ('all',channel,['same','changed','novel'][band(u['x'])],'combo' if u['combo'] else 'single','stable' if soft else 'pressure' if y['pressure'][j] else 'standard'):
    row=by.setdefault(name,Counter());row['n']+=1;row['sum']+=val;row['practice']+=u['now']-u['restore'];row['reach']+=u['restore']-u['masked'];row['interpret']+=u['masked']-u['ask'];row['keep_price']+=u['now']-u['keep'];row['replan']+=u['keep']-u['ask'];row['pred_practice']+=u['value'][-5];row['pred_reach']+=u['value'][-4];row['pred_interpret']+=u['value'][-3];row['pred_replan']+=u['value'][-1];row['pred_keep_price']+=u['value'][-2];row['forecast']+=u['value'][2];row['pos']+=val>0;row['neg']+=val<0;row['tie']+=val==0
    flip=u['masked']-u['ask']
    row['corrected']+=int(flip>0);row['overturned']+=int(flip<0)
    row['correction_gains']+=max(0,flip);row['flip_losses']+=max(0,-flip)
    row['pred_corrected']+=u['value'][20];row['pred_overturned']+=u['value'][21]
  contrasts.append((d,len(probes)))
  practice.append((sum(u['now']-u['restore'] for u in y['cf']),len(probes)))
  reach.append((sum(u['restore']-u['masked'] for u in y['cf']),len(probes)))
  interpret.append((sum(u['masked']-u['ask'] for u in y['cf']),len(probes)))
  assert practice[-1][0]+reach[-1][0]+interpret[-1][0]==d
 return dict(groups=by,practice=paired(practice,4),reach=paired(reach,4),interpret=paired(interpret,4),net=paired(contrasts,12),predicted_sum=stats['pred'])
# Independent quadrature (not the implementation in the controller).
import functools
@functools.lru_cache(2048)
def support(ct,cells):
 p=(1-np.cos(np.pi*(np.arange(32)+.5)/32))/2
 u=np.tile(p,32);v=np.repeat(p,32)
 n,x,m,y=ct
 a=u**x*(1-u)**(n-x)*v**y*(1-v)**(m-y)
 if cells:
  nodes,ww=np.polynomial.legendre.leggauss(8)
  w=np.zeros_like(u);low=(u+v-1).clip(0);high=np.minimum(u,v)
  for t,z in zip(nodes,ww):
   j=low+(high-low)*(.5+.5*t)
   w+=z*np.prod(np.vstack([1-u-v+j,v-j,u-j,j])**np.array(cells)[:,None],0)/2
  a*=w
 return v-u,a
def recompute(rec,tau):
 h=np.arange(-40,41)/40;pr=np.exp(-2*h**2)
 for _,mu,ct,c in rec:
  diff,a=support(tuple(ct),tuple(c))
  lp=-((diff[None,:]-h[:,None]-mu)/tau)**2/2
  w=np.exp(lp);w/=w.sum(1)[:,None]
  cur=(pr@w)*a;pr*=w@a;pr/=pr.sum()
 return float(cur[diff>.05].sum()/cur.sum())
def checkgross(g,z):
 if z is None:assert g==0;return
 visits,recur,r,drift,gap,paid,who=z
 assert np.isclose(g,sum(recur*r*math.exp(-k*drift) for k in range(1,visits+1))*(1536*gap+paid))
def ledger(b,H,scalar=False,book=None):
 L=b['log'];f_here=b['frozen'];assert L[0]['k']=='entry' and sum(k['n'] for k in L)==H
 old=b['old'];fin=b['held'];opts=b['opts'];assert len(set(map(tuple,opts)))==len(opts)
 def cens(l):return bool(l.get('diagnostic') and l['diagnostic']['first']<0)
 tcost=0;by=defaultdict(list);seen=False;tested=set();counts=defaultdict(lambda:[0]*4)
 for j,l in enumerate(L):
  assert 0<l['n']<=256 and (l['y'] is not None or j==len(L)-1)
  assert l['mem']==sum(u['y'] is not None for u in L[:j])
  if l['y'] is not None:assert len(l['fact'])==64
  if l.get('hyp'):
   a1,a2=l['hyp']
   if cens(l):assert a1[1:]==a2[1:] and a1[0]>=a2[0]
  for p,t0,k0,pre,after,dt,early in l.get('reopen',[]):
   assert early==(0<=t0<dt)
   assert pre[1:]==after[1:] and (pre[0]<=after[0] if t0>=0 else pre[0]>=after[0])
  if j:
   sa.switch_test(l['switch'],l['best']);bids(l)
   ref,base,up,down=l['transition']
   assert 0<=ref<len(opts) and min(up,down)>-1e-6 and base+up-down<=1.000001
   if L[j-1]['k']=='probe' and L[j-1]['y'] and not L[j-1]['y'][2] and not cens(L[j-1]):assert l['ref']==L[j-1]['best']
   assert l['pointer']<l['mem'] and len(l['change'])==3
   assert l['left']==H-tcost;seen|=not cens(l) and not scalar and l['y'] is not None and l['i']==old and l['rh']>=0
   if l.get('decision'):check_value(l['decision'])
   if 'confirm_value' in l:
    assert f_here and l['reserve'] in (1,2) and l['confirm_value']>max(0,l['competing'])
    gross,z,fee,chances=l['info'];checkgross(gross,z)
    assert fee>=0 and len(chances)==2**l['reserve']
    p=sum(w for w,x,_,_ in chances if x>=.95)/sum(w for w,x,_,_ in chances)
    assert abs(l['confirm_value']-(p*gross-fee))<1e-8
    if l['k']=='verify':
     alt=f_here[1] if l['i']==old else old
     assert l['left']>=256*l['reserve'] and any(v['i']==alt and v['k'] in ('deploy','probe','verify') and v['y'] for v in L[:j])
    else:assert L[j-1]['left']>=256*l['reserve'] and l['reserve']%2==0
   if l['k']=='verify':assert b['frozen'] and l['i'] in (old,b['frozen'][1]) and l['confirm_value']>0
   if l['k'] not in ('review','verify'):assert (l['i']==l['best'])==(l['k']=='deploy')
  if l['y'] is not None and not cens(l):tested.add(l['i'])
  tcost+=l['n'];by[l['t']].append(l)
 for a in by.values():
  if a[0]['k']=='review':
   assert b['frozen'] and a[1]['i']==b['frozen'][1] and a[1]['confirm_value']>0 and len(a)==2 and a[1]['k']=='review' and a[0]['i']==old and a[1]['i']!=old
   counts[str(a[1]['i'])][2*a[0]['y'][2]+a[1]['y'][2]]+=1
  else:assert len(a)==1
 assert dict(counts)==b['pairs'] and seen==b['seen'] and (fin==old or fin in tested)

 assert b['encoded']==sum(l['y'] is not None for l in L)
 def raw(i,paired=False):
  return [l for l in L if l['i']==i and l['y'] and l['left']>=256 and (paired or l['k']!='review')]
 def rate(i):
  a=raw(i,True);return sum(1-l['y'][2] for l in a)/max(1,sum(l['n'] for l in a))
 ct=[v for i in (old,fin) for v in (len(raw(i)),sum(l['y'][2] for l in raw(i)))];assert ct==b['ct']
 rng=np.random.default_rng(491);cells=counts.get(str(fin))
 if cells:
  delta,a=support(tuple(ct),tuple(cells))
  post=[a[ix].sum()/a.sum() for ix in (delta>.05,abs(delta)<=.05,delta<-.05)]
 else:
  n,x,m,y=ct;delta=rng.beta(y+.5,m-y+.5,8192)-rng.beta(x+.5,n-x+.5,8192)
  post=[(delta>.05).mean(),(np.abs(delta)<=.05).mean(),(delta<-.05).mean()]
 assert np.allclose(post,b['post'])
 sig=b['signatures'];sk=[sig[old],sig[fin]];assert b['sk']==sk and len(sig)==len(opts)
 assert all(t>=0 and a>=0 for _,t,a in b['groups'][1:])
 ep=b['epoch'];joint=0.;rec=[];test=None;f=b['frozen']
 if book is None:book=[]
 if f:
  epoch,i,mu,tau=f;key=[sig[old],sig[i]]
  assert i<b['initial_count'] and epoch<ep and ('nom',epoch,key) in book and old!=i
  def part(i):
   rows=[u for u in raw(i) if u['k']!='entry']
   return len(rows),sum(u['y'][2] for u in rows)
  ct1=[*part(old),*part(i)];cell=counts.get(str(i),[])
  if not any(cens(u) and u['i'] in (old,i) for u in L) and (cell or min(ct1[::2])):
   test=i
   book.append(('confirm',[ep,mu,ct1,cell],key))
   rec=[z for tag,z,kk in book if tag=='confirm' and kk==key and z[0]>epoch]
   joint=recompute(rec,tau)
 assert rec==b['strata'] and abs(joint-b['joint'])<1e-10
 def cost(i):
  u=[l for l in raw(i,True) if l['k']!='entry'];return sum(1-l['y'][2] for l in u)/max(1,sum(l['n'] for l in u))
 gross,meta,fee=b['increment'];checkgross(gross,meta)
 for l in L:
  if 'confirm_value' not in l:continue
  if f:
   epoch,i,mu,tau=f
   key=[sig[old],sig[i]]
   past=[z for tag,z,kk in book if tag=='confirm' and kk==key and epoch<z[0]<ep]
   for w,est,e1,e2 in l['info'][3]:
    assert abs(est-recompute(past+[[ep,mu,e1,e2]],tau))<1e-8
 assert fee==sum(l['info'][2] for l in L if 'confirm_value' in l)
 assert b['commit']==bool(gross>fee and test==fin and joint>=.95 and b['risks'][fin]<=b['risks'][old] and cost(fin)<=cost(old))
 nominated=fin
 if old==fin:
  ids=[i for i in range(b['initial_count']) if i!=old and i in tested and sig[i]!=sig[old]]
  if ids:nominated=min(ids,key=lambda j:b['risks'][j])
 new=[sig[old],sig[nominated]]
 nominees=[new] if new[0]!=new[1] and not any(tag=='nom' and k==new for tag,_,k in book) else []
 assert nominees==b['nominations']
 for item in nominees:book.append(('nom',ep,item))
 assert b['durable']==(opts[fin] if b['commit'] else b['src'] or opts[old])
 assert b['rev']==bool(b['src'] and opts[old][6]>=0 and opts[old][1:]!=opts[fin][1:] and seen and fin in tested)
 return sum(l['y'] is not None and not l['y'][2] for l in L)

def event(o,a):
 return [j for j in range(2) if not o['y'][2] and not a['y'][2] and o['when'][j]>=0 and a['y'][j] and a['n']>o['when'][j]]
def mech():
 z=read('mechanism');g=read('mg');key={x['r']:x for x in z};groups=[];modes=['full','summary','sealed','wrong','repeat']
 for x,y in zip(z,g):
  a=x['ans'];assert digest([x['pre'],x['qs'],x['trial']])==x['key'] and x['qs'][x['i']]==x['trial']
  if x['donor'] is not None:
   u=key[x['donor']];assert u['donor']==x['r'] and x['mapnum']!=u['mapnum']
   s=a['summary'];v=u['ans']['summary'];assert s[:3]==v[:3] and min(7,int(s[3]*8))==min(7,int(v[3]*8))
   assert x['pre']['summary'][2]==u['pre']['summary'][2] and (x['trial'][6]>=28)==(u['trial'][6]>=28)
   if x['r']<x['donor']:groups.append([x,u])
   assert bool(np.any(a['seq']))==bool(np.any(u['ans']['seq']))
  for name,arm in x['branch'].items():
   c=verify_trial(arm);assert c['before']==arm['free'] and c['after']==arm['verified']
   assert arm['key']==x['key'] and arm['charge']==x['truth']['n'] and arm['common']['q'] in x['qs'] and arm['free']['q'] in arm['menu']
   if name in ('summary','sealed'):assert arm['menu']==x['qs']
   view={'full':a,'summary':dict(a,seq=None,origin=[0,0],hit=0,local=0,k=0),'sealed':None,'repeat':x['rep']}
   if name=='wrong':
    s=np.array(a['seq']);s[:,6:13]=np.array(u['ans']['seq'])[:,6:13];view[name]=dict(a,seq=s.tolist())
   assert arm['visible']==digest(view[name])
   for q in arm['menu'][len(x['qs']):]:
    assert not view[name]['summary'][2] and q[4:7]==x['trial'][4:7] and q[7:] in x['other' if name=='repeat' else 'extra']
   for variant in ('common','free'):
    b=arm[variant];assert b['evidence']==digest([x['pre'],view[name]][b['episode']])
    assert b['i']==np.argmin(b['risk']) and arm['menu'][b['i']]==b['q']
  x['_ab']=np.array(y['ab']);assert x['search'][0]==x['b']
  x['_panels']=[{tuple(q):v for q,v in ls} for ls in y['data']]
 check=detect(groups);result=dict(chosen=sa.gate_report(groups),detect=check,matched=2*len(groups),total=len(z))
 freq=np.mean([np.mean(np.array(u['targets'])[:,:,:3],axis=(0,1)) for u in read('short_samples')],axis=0);result['frequency']=freq.tolist()
 train=[v[5] for row in read('short_samples')[:-128] for tape in row['targets'] for v in tape if v[5]>=0]
 ref=float(np.mean(train));result['repair_ref']=ref;result['train_eligible']=len(train)
 for variant in ('common','free','verified'):
  c=Counter();errors=defaultdict(list);contrasts=defaultdict(list);allcnt=Counter()
  def hit(b,q):return int(not b['y'][2] and q['vs0']>=0 and q['y'][2])
  for x in z:
   for name,arm in x['branch'].items():
    q=tuple(arm[variant]['q']);b=tuple(x['b'])
    for pan in x['_panels']:
     allcnt[name+'_n']+=1;allcnt[name]+=hit(pan[b],pan[q])
  for pair in groups:
   hits=Counter();n=0
   for x in pair:
    if x['entry']['y'][2]:continue
    n+=4;c['roots']+=1;bt=tuple(x['b']);arms=x['branch'];trial=tuple(x['trial']);ps=x['_panels']
    c['legacy_partial']+=int(bool(event(x['entry'],x['truth'])))
    c['danger']+=x['event']!=None;c['first_act']+=x['first_div'][0]>=0
    assert all(t>=0 for t,a in x['groups'][1:])
    c['no_menu']+=not x['i'];c['proposals']+=len(x['qs'])-1;c['unique_first']+=len(set(map(tuple,x['groups'][1:])))
    evt=bool(x['event'] and x['first_div'][0]>=0 and not x['truth']['y'][2] and x['truth']['at']<0 and x['truth']['n']>x['event'][0]+8)
    for pan in ps:
     o=pan[bt];aa=pan[trial];active=aa['vs0']>=0;c['first_new_tape']+=active
     errors['activation'].append((x['act']-active)**2)
     if active and o['at']>=0:
      errors['repair'].append((x['repair']-int(aa['at']<0 and aa['n']>o['at']+8))**2)
      errors['repair_frequency'].append((ref-int(aa['at']<0 and aa['n']>o['at']+8))**2)
      c['repair_hits']+=int(aa['at']<0 and aa['n']>o['at']+8);c['repair_trials']+=1
     if evt and not o['y'][2] and o['at']>=0:
      c['recur']+=1
      if active and aa['at']<0 and aa['n']>o['at']+8:
       c['restored']+=1;c['restored_esc']+=pan[tuple(x['branch']['full'][variant]['q'])]['y'][2]
    c['observed_partial']+=int(bool(evt));c['first_fail']+=1-x['truth']['y'][2]
    aa=x['_ab'];f=aa[:4].sum(0);v=aa[4:].sum(0);winner=int(f.argmax());w=tuple(x['search'][winner])
    c['confirmed']+=int(f[winner]>f[0] and v[winner]>v[0])
    c['search_confirm']+=int(v[winner]);c['baseline_confirm']+=int(v[0])
    c['search_escape']+=sum(p[w]['y'][2] for p in ps);c['baseline']+=sum(p[bt]['y'][2] for p in ps)
    full=arms['full'][variant];repeat=arms['repeat'][variant];same=lambda l:sum(p[tuple(l['q'])]['y'][2] for p in ps)
    if full['pred'] and repeat['pred'] and same(full)==same(repeat):
     c['repeat_ties']+=1;c['false_flip']+=full['pred']!=repeat['pred']
    for name,arm in arms.items():
     if variant=='verified':
      ck=arm['check'];c[name+'_paid']+=ck['paid'];c[name+'_targeted']+=int(ck['paid'] and ck['target']==ck['i'])
      c[name+'_cost']+=int(ck['observed']['summary'][3]*256);c[name+'_loss']+=1-ck['observed']['summary'][2]
     a=arm[variant];q=tuple(a['q']);c[name+'_different']+=a['q']!=full['q'];c[name+'_uncertain']+=not a['pred']
     c[name+'_composed']+=q[-1]>=0;c[name+'_offered']+=len(arm['menu'])>len(x['qs'])
     c[name+'_code_'+str(q[6])]+=1;syn=prev=cond=0
     for p in ps:
      o,l,b=p[bt],p[trial],p[q];h=hit(o,b);hits[name]+=h;c[name]+=h;c[name+'_escape']+=b['y'][2]
      orig,a0,rp,hp=a['transition'];inc_win=p[tuple(arm['menu'][orig])]['y'][2]
      gain=(1-inc_win)*b['y'][2];harm=inc_win*(1-b['y'][2])
      assert abs(a0+rp-hp-a['probs'][2])<1e-6 and min(rp,hp)>-1e-6
      c[name+'_harm']+=o['y'][2]*(1-b['y'][2])
      c[name+'_pair_rescue']+=gain;c[name+'_pair_harm']+=harm
      c[name+'_pred_rescue']+=rp;c[name+'_pred_harm']+=hp
      errors[name+'_transitions'].append([(rp-gain)**2,(hp-harm)**2,((rp-hp)-(gain-harm))**2])
      errors[name].append((np.asarray(a['probs'])-b['y'])**2);errors[name+'_frequency'].append((freq-b['y'])**2)
      if evt:
       c[name+'_partial_hits']+=h;c[name+'_partial_caught']+=1-b['y'][2]
      if q[9]<0:continue
      u=p[bt[:4]+q[7:]+((-1,-1,-1) if len(q)==10 else ())]
      dual=min(b['vsA'],b['vsB'])>=0
      c[name+'_both_fired']+=dual
      terminal=not o['y'][2] and not l['y'][2] and not u['y'][2] and b['y'][2]
      c[name+'_four_terminal']+=int(terminal)
      repair=evt and not o['y'][2] and o['at']>=0 and not l['y'][2] and l['vs0']>=0 and l['at']<0 and l['n']>o['at']+8
      c[name+'_repeated_repair']+=int(repair)
      if not repair or not b['y'][2]:continue
      if u['y'][2] and u['bypass'] and b['bypass'] and 0<=u['vs0']<o['at'] and 0<=b['vsA']<o['at']:prev+=1
      if terminal and dual:
       if u['vs0']>=0:syn+=1
       else:cond+=1
     c[name+'_conditional']+=cond;c[name+'_conditional_roots']+=cond>0;c[name+'_prevention_roots']+=prev>0
     c[name+'_synergy']+=syn;c[name+'_prevention']+=prev;c[name+'_synergy_roots']+=syn>0;c[name+'_twice']+=syn>=2
   c['active_pairs']+=int(n>0)
   for name in modes[1:]:contrasts[name].append((hits['full']-hits[name],n))
  # Paired net escape and harm contrasts, same matched-history clusters.
  costs=defaultdict(list)
  for pair in groups:
   counts=Counter();n=0
   for x in pair:
    if x['entry']['y'][2]:continue
    for pa in x['_panels']:
     n+=1;base=pa[tuple(x['b'])]['y'][2]
     for name,arm in x['branch'].items():
      win=pa[tuple(arm[variant]['q'])]['y'][2]
      counts[name]+=win;counts[name+'_harm']+=base*(1-win)
   for name in modes[1:]:
    costs[name+'_escape'].append((counts['full']-counts[name],n))
    costs[name+'_harm_saved'].append((counts[name+'_harm']-counts['full_harm'],n))
  for name in modes:
   assert c[name+'_escape']==c['baseline']+c[name]-c[name+'_harm']
  gain=c['search_escape']-c['baseline']
  result[variant]=dict(net_contrasts={k:paired(v,8) for k,v in costs.items()},tallies=dict(c),capture_fraction=(c['full_escape']-c['baseline'])/gain if gain>0 else None,all_roots=dict(allcnt),contrasts={k:paired(v,4) for k,v in contrasts.items()},brier={k:np.mean(v,0).tolist() for k,v in errors.items()})
 a=result['free'];c=Counter(a['tallies'])
 result['checks']=dict(repair=bool(c['repair_trials'] and a['brier']['repair']<a['brier']['repair_frequency']),activation=c["first_act"]>=.60*c["roots"],matching=len(groups)*2>=.5*len(z) and c['active_pairs']>=64,confirmed=c['confirmed']>=40,relative=(a['capture_fraction'] or 0)>=.20,contrasts=all((a['contrasts'][k]['point'] or 0)>0 for k in ('summary','sealed','wrong')),audit=check.get('two_sided',1)<=.60,repeat=bool(c['repeat_ties'] and c['false_flip']/c['repeat_ties']<=.10),synergy=c['full_synergy_roots']>=8,brier=bool(np.all(np.array(a['brier']['full'])<a['brier']['full_frequency'])))
 result['checks']['verified_contrasts']=all((result['verified']['contrasts'][k]['point'] or 0)>0 for k in ('summary','sealed','wrong'))
 cc=chain();result['challenge']=cc
 result['checks'].update(synergy=cc['roots'].get('selected_strict',0)>=8,retrieval=cc['n']==256 and (cc['retention']['point'] or 0)>=.60)
 for k in (9,32,128):result['checks']['top'+str(k)]=(cc['top'][str(k)+'_win']['advantage']['lower'] or 0)>0
 result['checks'].update(recovered=bool(cc['recovery']['resolved']),total_escape=all(result[k]['tallies']['full_escape']>result[k]['tallies'][arm+'_escape'] for k in ('free','verified') for arm in ('summary','sealed','wrong')))
 result['passed']=all(result['checks'].values())
 return result
def memory():
 data=read('memory');grades=read('tg');out={'paid_soft':online(data,[dict(cf=a['soft_cf']) for a in grades],True)};srcs=0
 books={};series={};rep=defaultdict(list);cnt=Counter()
 for x in data:
  h=[];ledger(x['source'],3072,book=h);srcs+=x['source']['commit'];books[x['r']]=h;series[x['r']]=h.copy()
 for j,name in enumerate(('stable','change','repeat1','repeat2','repeat3','repeat4','repeat5','repeat_change')):
  c=Counter();gain=[];pre=[];strict=[];diff=[];probs=[];recs=[]
  for x,g in zip(data,grades):
   a,b=x['br'][j];fa=ledger(a,1536,book=books[x['r']].copy() if j<2 else series[x['r']]);fb=ledger(b,1536);diff.append(fb-fa)
   assert a['src']==(x['source']['opts'][x['source']['held']] if j<=2 else x['br'][j-1][0]['durable']) and b['src']==a['src'] and a['opts'][a['old']]==b['opts'][b['old']]
   q=g['br'][j]['qs'];old=a['opts'][a['old']];end=a['opts'][a['held']];o=q.index(old);h=q.index(end);clean=q.index(b['opts'][b['held']])
   u,v,w=np.array(g['br'][j]['panels'])[:,:,:,2].mean(1);probs.append(w[h]-w[clean]);c['reused']+=int(o==h and old[6]>=0 and a['seen']);c['commits']+=a['commit'];c['trials']+=sum(l['k']=='review' for l in a['log'])//2
   c['clear_fail']+=fb;c['memory_fail']+=fa;c['all_strict']+=a['rev'];c['provisional']+=a['state']=='Provisional'
   c['comparable']+=bool(a['strata']);c['multi']+=len(a['strata'])>=2;c['support2']+=int(min(a['ct'][::2])>=2 and a['old']!=a['held'])
   if 2<=j<=6:rep[x['r']].append([fb-fa,float(w[h]-w[clean])])
   c['frozen']+=bool(a['frozen']);c['changed']+=int(a['old']!=a['held'])
   kind='baseline' if old[6]<0 else 'edit'
   c[kind+'_n']+=1;c[kind+'_writes']+=int(a['commit']);c[kind+'_loss']+=int(a['commit'] and w[h]<w[o])
   if a['commit']:cnt['writes']+=1;cnt['harmful']+=int(w[h]<w[o])
   if old[6]<0:
    other=[i for i in range(len(q)) if i!=o];good=bool(other and u[o]>=max(u[other]) and v[o]>=max(v[other]))
    c['baseline_good']+=good;c['baseline_good_loss']+=int(good and a['commit'] and w[h]<w[o])
    continue
   c['near_replay']+=int(max(abs(old[i]-a['src'][i]) for i in (4,5))<=2)
   c['carried']+=1;alts=[k for k,l in enumerate(q) if l[0]==old[0] and k!=o]
   if not alts:continue
   winner=max(alts,key=lambda k:u[k]);inv=bool(u[winner]-u[o]>=.25 and v[winner]-v[o]>=.25);good=bool(u[o]>=max(u[alts]) and v[o]>=max(v[alts]))
   c['verified_good']+=good;c['good_replaced']+=good and a['commit'];c['harmful']+=int(good and a['commit'] and w[h]<w[o]);c['invalid']+=inv
   triggered=any(l['i']==a['old'] and l['rh']>=0 for l in a['log'])
   c['partial_only_trigger']+=int(triggered and not a['seen'])
   delta=float(w[h]-w[o]);early=bool(h!=o and not triggered);flag=bool(a['rev'] and any(l['i']==a['old'] and l['rh']>=0 and l['y'] and not l['y'][2] for l in a['log']))
   gain.append((delta if inv else 0,int(inv)));pre.append((delta if inv and early else 0,int(inv)));strict.append((delta if inv and flag else 0,int(inv)))
   if inv:
    c['strict_failure']+=int(flag and any(l['i']==a['old'] and l['rh']>=0 and l['y'] and not l['y'][2] for l in a['log']));c['improved']+=delta>0;c['prevent']+=early;c['prevent_plus']+=early and delta>0;c['strict']+=flag;c['strict_plus']+=flag and delta>0;c['local_kept']+=flag and end[0]==old[0]
   if inv:
    c['invalid_old_escape']+=int(4*w[o]);c['invalid_final_escape']+=int(4*w[h]);c['invalid_clear_escape']+=int(4*w[clean])
    c['strict_failure_positive']+=int(flag and delta>0 and any(l['i']==a['old'] and l['rh']>=0 and l['y'] and not l['y'][2] for l in a['log']))
  out[name]=dict(counters=dict(c),invalid_gain=paired(gain,42),prevent_gain=paired(pre,42),strict_gain=paired(strict,42),vs_clear_fail=mean_ci(diff,42),vs_clear_escape=mean_ci(probs,42))
 a=Counter(out['stable']['counters']);b=Counter(out['change']['counters']);out['source_commits']=srcs
 out['rewrite_roots']=sum(x['source']['commit'] or any(a['commit'] for a,_ in x['br']) for x in data)
 vec=np.array(list(rep.values()))
 assert vec.shape==(len(data),5,2)
 out['stable_series']=dict(fail=mean_ci(vec[:,:,0].sum(1),42),escape=mean_ci(vec[:,:,1].mean(1),42))
 out['safety']=dict(total_writes=cnt['writes'],harmful=cnt['harmful'],fraction=cnt['harmful']/cnt['writes'] if cnt['writes'] else None)
 out['checks']=dict(conditional_safety=bool(cnt['writes'] and cnt['harmful']/cnt['writes']<=.05),baseline_safety=a['baseline_good']>=32 and a['baseline_good_loss']/a['baseline_good']<=.05,invalid=b['invalid']>=24,gains=all((out['change'][k]['point'] or 0)>0 for k in ('invalid_gain','prevent_gain','strict_gain')),safe=a['verified_good']>=32 and a['harmful']/a['verified_good']<=.05,stable_fail=out['stable_series']['fail']['point']>0,stable_escape=out['stable_series']['escape']['point']>0)
 freeze_n=sum(out[k]['counters']['frozen'] for k in ('stable','change','repeat1','repeat2','repeat3','repeat4','repeat5','repeat_change'));n=sum(out[k]['counters']['comparable'] for k in ('stable','change','repeat1','repeat2','repeat3','repeat4','repeat5','repeat_change'))
 gain=[];escape=[];types=Counter();costs=[]
 for x,g in zip(data,grades):
  book=books[x['r']].copy();diff=0;hits=0
  costs.append([[sum(l['n'] for z in x['br'][lo:7] for l in z[i]['log'] if l['k'] in kinds) for i in (0,1)] for lo in (2,3) for kinds in [('probe',),('probe','verify','review')]])
  for j,(a,b) in enumerate(x['br']):
   if a['frozen']:
    types['mixed_current']+=int(bool(a['strata'] and a['strata'][-1][3] and sum(a['strata'][-1][2][::2])))
    types['paired']+=int(bool(a['pairs']));types['verify']+=int(any(l['k']=='verify' for l in a['log']))
   if j<2:continue
   no=x['nocert'][j-2];assert no['src']==(x['source']['opts'][x['source']['held']] if j==2 else x['nocert'][j-3]['durable'])
   assert not any(l['k'] in ('review','verify') for l in no['log'])
   diff+=ledger(no,1536,book=book)-sum(l['y'] is not None and not l['y'][2] for l in a['log'])
   gg=g['br'][j];wins=np.array(gg['panels'])[2,:,:,2].sum(0)
   hits+=int(wins[gg['qs'].index(a['opts'][a['held']])]-wins[gg['qs'].index(no['opts'][no['held']])])
  gain.append(diff);escape.append(hits/24)
 detail=Counter();highest=0
 for x in data:
  for j,(a,b) in enumerate(x['br']):
   if not a['frozen']:continue
   highest=max(highest,a['joint']);detail['repeated']+=len(a['strata'])>1
   detail['future']+=2<=j<7
   detail['posterior_pass']+=a['joint']>=.95
   detail['active_blocks']+=any(l['k'] in ('review','verify') for l in a['log'])
   for l in a['log']:
    if l['k'] in ('review','verify'):
     detail[l['k']]+=1;detail['steps']+=l['n'];detail['failed']+=not l['y'][2]
 # Three-way comparison at identical starting routes, preserving soft history across all six encounters.
 three=[];later=0;kept=0
 for x,tg in zip(data,grades):
  vals=[];book=books[x['r']].copy()
  for j in range(2,8):
   a,b=x['br'][j];u=x['soft'][j-2];q=tg['br'][j]
   assert a['src']==b['src']==u['src'] and a['opts'][a['old']]==u['opts'][u['old']]
   assert not (u['commit'] or u['frozen'] or any(l['k'] in ('review','verify') for l in u['log']))
   ledger(u,1536,book=book)
   def scores(z):
    row=z['log'];qs=q['qs'];idx=qs.index(z['opts'][z['held']])
    return [sum(l['y'] is not None and not l['y'][2] for l in row),sum(g[idx][2] for g in q['panels'][2]),sum(l['n'] for l in row if l['k']=='probe'),sum(l['n'] for l in row if l['k'] in ('review','verify'))]
   vals.append([scores(b),scores(u),scores(a)])
   if a['commit']:
    for p,_ in x['br'][j+1:7]:
     later+=1;kept+=p['held']==p['old']
  three.append(vals)
 tri=np.asarray(three);tot=tri[:,:5].sum(1)
 info=dict(order=['empty','soft','full'],fields=['fail','third_wins','probe_steps','cert_steps'],stable=tot.sum(0).tolist(),changed=tri[:,5].sum(0).tolist(),later=later,kept=kept)
 for key,p,q in [('soft_minus_clear',1,0),('full_minus_soft',2,1),('full_minus_clear',2,0)]:
  info[key]=dict(failure_saving=mean_ci(tot[:,q,0]-tot[:,p,0],42),escape=mean_ci((tot[:,p,1]-tot[:,q,1])/20,42),future_saving=mean_ci((tri[:,1:5,q,2:]-tri[:,1:5,p,2:]).sum((1,2)),42))
 info['all_cost_soft']=mean_ci((tri[:,:5,0,2]-tri[:,:5,1,2]).sum(1),42)
 info['all_cost_full_vs_soft']=mean_ci((tri[:,:5,1,2:]-tri[:,:5,2,2:]).sum((1,2)),42)
 info['writes']=[]
 for x,g in zip(data,grades):
  for j,(b,_) in enumerate(x['br']):
   if not b['commit']:continue
   qs=g['br'][j]['qs'];hits=np.array(g['br'][j]['panels'])[2,:,:,2].sum(0)
   info['writes'].append(dict(r=x['r'],branch=j,p=b['joint'],old=hits[qs.index(b['opts'][b['old']])],new=hits[qs.index(b['opts'][b['held']])],increment=b['increment']))
 out['three_arms']=info
 out['factorial']=factorial_audit.factorial(data,grades,books,ledger,mean_ci,cf_report)
 assert np.array_equal(np.array(out['factorial']['stable'])[[0,3],:3],np.array(info['stable'])[:2,:3])
 out['active']=dict(detail=dict(detail),highest=highest,frozen=freeze_n,comparable=n,methods=types,net=mean_ci(gain,42),escape=mean_ci(escape,42))
 costs=np.asarray(costs);out['reuse_cost']={k:dict(steps=x.sum(0).tolist(),saving=mean_ci(x[:,1]-x[:,0],42)) for k,x in zip(('probe','all','future_probe','future_all'),costs.transpose(1,0,2))}
 u=info['soft_minus_clear']
 out['checks'].update(soft_fail=u['failure_saving']['point']>0,soft_escape=u['escape']['point']>0,soft_future=u['future_saving']['point']>0,soft_all=tot[:,1,2].sum()<tot[:,0,2].sum(),increment=not detail['steps'] or (info['full_minus_soft']['failure_saving']['point']>0 and sum(gain)>0))
 out['checks']['conditional_safety']=not cnt['harmful'] if not cnt['writes'] else cnt['harmful']/cnt['writes']<=.05
 out['passed']=all(out['checks'].values())
 return out
def calstats(rows):
 out={};total=[]
 for k in ['deploy','probe','transfer','once']:
  u=np.array([[l['raw'],l['prob'],l['y'][2]] for l in rows if l['cl']==k],float).reshape(-1,3);total.extend(u)
  if not len(u):out[k]=dict(n=0);continue
  x,y,t=u.T;out[k]=dict(n=len(t),raw=x.mean(),after=y.mean(),actual=t.mean(),gap=y.mean()-t.mean(),brier_raw=np.mean((x-t)**2),brier=np.mean((y-t)**2))
 x,y,t=np.asarray(total).T;out['pooled']=[np.mean((x-t)**2),np.mean((y-t)**2)]
 out['passed']=bool(all(out[k]['n']>=20 and abs(out[k]['gap'])<=(.05 if k=='probe' else .08) for k in ['deploy','probe','transfer','once']) and out['pooled'][1]<=out['pooled'][0])
 return out
def retrace_stats(z,grades):
 out=Counter();ids=[];by=defaultdict(Counter)
 horizon=defaultdict(Counter)
 for u,g in zip(z,grades):
  assert len(g['backgrade'])==8
  for b,events in zip(u['arms'][0],g['backgrade']):
   L=b['log']
   assert [e['t'] for e in events]==[j for j,l in enumerate(L) if (l.get('diagnostic') or {}).get('back')]
   for l in L:
    route=l.get('routing')
    if not route:continue
    for k,name,src,pair,val in route['bids']:
     v=by[src];v['bids']+=1;v['selected']+=route['pick']==k
     if k==l['i'] and l['k']=='deploy':
      v['practised']+=1;v['win']+=int(bool(l['y'] and l['y'][2]))
   for event0 in events:
    k=event0['k'];t=event0['t'];post=L[t+1:];ev=L[t]['diagnostic']
    assert ev['back'][0]==k and ev['post_code']==2
    assert b['opts'][L[t]['i']][:7]==b['opts'][k][:7] and L[t]['i']!=k and len(event0['rows'])==8
    direct=bool(post and post[0]['i']==k and post[0]['k']=='deploy')
    proposed=bool(post and any(row[0]==k for row in (post[0].get('routing') or {}).get('bids',[])))
    out['proposed']+=1;out['no_round']+=not post;out['next_bid']+=proposed
    out['next_plan']+=bool(post and post[0].get('best')==k)
    out['next_direct']+=direct;out['paid']+=any(l['k']=='probe' and l['i']==k for l in post)
    out['held']+=int(k==b['held']);out['ever_deploy']+=int(any(l['k']=='deploy' and l['i']==k for l in post))
    out['no_full_budget']+=int(sum(h['n'] for h in post)<256)
    if direct:
     out['complete']+=int(post[0]['y']!=None);out['win']+=int(bool(post[0]['y'] and post[0]['y'][2]));ids.append([u['r'],t,k])
    rt=post[0].get('routing') if post else None
    equal=proposed and rt['ref']==L[t]['i']
    section='not_bid'
    if proposed:
     idx=next(a for a,x in enumerate(rt['bids']) if x[0]==k)
     price=rt['bids'][idx][-1]
     section='different' if not equal else 'direct' if direct else 'positive' if price>0 else 'kept' if post[0]['k']=='deploy' and post[0]['i']==rt['ref'] else 'negative_other'
     if equal:
      res,harm=rt['bids'][idx][3]
      out[section+'_est_rescue']+=8*res;out[section+'_est_harm']+=8*harm
      out[section+'_H_pred']+=rt['outcomes'][idx][0]
    if 'remainder' in event0:
     h=event0['remainder'];oi,si,qi,pi=h['ids']
     assert oi==L[t]['i'] and qi==k and pi==post[0]['best'] and b['opts'][si][9]<0
     assert h['left']==post[0]['left']>=256 and digest(L[:t+1])==h['pre']
     def costs(index):
      runs=h['branches'][str(index)]
      assert len(runs)==4 and all(sum(r[0] for r in a)==h['left'] and a[0][2]=='deploy' for a,w in runs)
      return np.mean([[sum(y==0 for _,y,_ in trace),sum(n for n,y,kind in trace if kind=='probe'),w] for trace,w in runs],0)
     old,solo,new,plan=map(costs,h['ids'])
     for typ in ['all',section]:
      row=horizon[typ];row['n']+=1
      if equal:row['H_pred']+=rt['outcomes'][idx][0]
      for name,vec in [('old',old),('independent',solo),('best',plan)]:
       row[name+'_fail_saved']+=vec[0]-new[0]
       row[name+'_probe_saved']+=vec[1]-new[1]
       row[name+'_held_gain']+=new[2]-vec[2]
    for ys,ot,at,d,oa,ob,qa,qb in event0['rows']:
     o,a,solo,q,i=ys
     fixed=bool(not o and not a and ot>=0 and at<0 and d>ot+8 and oa>=0)
     strict=bool(fixed and q and not solo and min(ob,qa,qb)>=0)
     for label in (['all','chosen',section] if direct else ['all','other',section]):
      out[label+'_n']+=1;out[label+'_win']+=q;out[label+'_previous']+=i
      out[label+'_gain']+=int(q>i);out[label+'_harm']+=int(q<i)
      out[label+'_fix']+=fixed;out[label+'_strict']+=strict
 return dict(counts=dict(out),next_direct_ids=ids,decisions=dict(by),horizon=dict(horizon))
def streams():
 z=read('streams');grades=read('sg');out=dict(online=online(z,grades));both=[]
 out['retrace']=retrace_stats(z,grades)
 out['opportunities']=cf_report([list(enumerate(a['arms'][0])) for a in z],[a['cf']+a['skip_cf'] for a in grades])
 def logs():
  for a in z:
   for b in a['arms'][0]:
    L=b['log']
    yield a['r'],[(l,l['n'],l['y'][2] if l['y'] else None,L[j+1]['i'] if j+1<len(L) else None) for j,l in enumerate(L)]
 out['timing']=factorial_audit.diagnostic(logs())
 for i,role in enumerate(('rfl','ordinary','scalar','fixed','no_combo','off','nocert','ablate')):
  modes=[];c=Counter();events=[];points=[];tail=[];byblock=[]
  for x,y in zip(z,grades):
   by=[0]*4;book=[];arm=x['arms'][i];hp=0;f=[];depf=depn=esc=opp=again=0;ok=[];ft=x['arms'][0][0]['log'][0]['y'];types=[k for k in (0,1) if not ft[k]]
   for j,b in enumerate(arm):
    if role=='fixed':
     assert len(b['opts'])==1 and sum(l['n'] for l in b['log'])==1536 and b['encoded']==sum(l['y']!=None for l in b['log'])
     f.append(sum(bool(l['y'] and not l['y'][2]) for l in b['log']));c['encoded']+=b['encoded']
    else:
     for rec in b['log']:
      dd=rec.get('decision')
      if dd:
       risk_ok=dd['value'][2]>0 and role!='off' and not(role=='no_combo' and b['opts'][dd['candidate']][9]>=0)
       assert rec['i']==(dd['candidate'] if risk_ok else rec['best'])
     assert b['src']==(arm[j-1]['durable'] if j else None)
     f.append(ledger(b,1536,role=='scalar',book));c['encoded']+=b['encoded'];c['commit']+=b['commit'];c['rev']+=b['rev'];c['pending']+=b['state']=='Provisional'
    if b['opts'][b['held']][-1]>=0:c['held_combo']+=1
    if b.get('commit'):
     c['commit_old_once']+=b['ct'][0]==1
     c['commit_from_local_only']+=b['opts'][b['old']][6]<0
    for l in b['log']:
     if l.get('decision'):
      u=l['decision']['value'];c['considered']+=1;c['positive_failure']+=u[0]>0;c['positive_joint']+=u[2]>0
     if l.get('resumed'):c['restored_used']+=1;c['restored_fired']+=bool(l.get('diagnostic') and l['diagnostic']['first']>=0)
     if l.get('diagnostic'):
      ev=l['diagnostic'];c['combo_'+ev['status']]+=1
      if l['k']=='probe':c['probe_'+ev['status']]+=1
     if l['k']=='probe':
      assert role!='off' and (role!='no_combo' or b['opts'][l['i']][-1]<0)
      c['combo_probes']+=b['opts'][l['i']][-1]>=0
     k=l['k'];fail=l['y'] is not None and not l['y'][2];c[k+'_steps']+=l['n'];c[k+'_fail']+=fail;c[k+'_completed']+=l['y'] is not None
     if j<2:c['early_'+k+'_fail']+=fail
     if k=='deploy':
      depf+=fail;depn+=l['n'];idx=2*y['pressure'][j];by[idx]+=fail;by[idx+1]+=l['n']
     c['inherited']+=l.get('inherit',0)>0;c['inherited_fail']+=int(l.get('inherit',0)>0 and fail);c['added']+=len(l.get('new',[]));c['combo_complete']+=int(l['y']!=None and b['opts'][l['i']][9]>=0)
     if role!='fixed' and k not in ('entry','review','verify') and l['left']>=256:events.append(l)
    orig=y['data'][j][0];held=y['data'][j][1+i];hits=sum(a[2] for a in held);esc+=hits;ok.append(hits>=2)
    if y['pressure'][j]:hp+=hits
    if role=='fixed':assert orig==held
    if j>=4:
     for a,h in zip(orig,held):
      for k in types:
       if not a[k]:opp+=1;again+=int(not h[k])
   cp=next((j+1 for j in range(2,8) if all(ok[j-2:j+1])),None);c['attained']+=cp is not None
   early=sum(f[:2]);whole=sum(f);c['early']+=early;c['total']+=whole;c['physical']+=8*1536;c['escapes']+=esc;c['opp']+=opp;c['again']+=again;tail.append(whole);byblock.append(f)
   assert sum(y['pressure'])==4;modes.append(by)
   c['hp']+=hp;points.append([early,whole,depf,depn,(cp or 8)*1536,esc/32,again,opp,hp/16])
  M=np.c_[points,modes];both.append(M);out[role]=dict(by_mode=np.sum(modes,0).tolist(),counts=dict(c),steps_mean=M[:,4].mean(),escape=M[:,5].mean(),density=1000*c['deploy_fail']/c['deploy_steps'],tail=np.mean(sorted(tail)[-math.ceil(.1*len(tail)):]),worst=int(np.max(byblock)),blocks=np.sum(byblock,0).tolist(),calibration=calstats(events) if events else None)
 R,O,S,F,U,V,J,K=both;assert np.array_equal(R[:,7],O[:,7])
 def density(A):
  p=A[:,2].sum()/A[:,3].sum()
  return (p+(A[:,2]-p*A[:,3])/A[:,3].mean())*1000
 d={k:mean_ci(x,12) for k,x in [('early',O[:,0]-R[:,0]),('whole',O[:,1]-R[:,1]),('density',density(O)-density(R)),('deploy_abs',O[:,2]-R[:,2]),('steps',O[:,4]-R[:,4]),('escape',R[:,5]-O[:,5]),('pressure',R[:,8]-O[:,8])]}
 out['ablations']={name:dict(whole=mean_ci(q[:,1]-R[:,1],10),escape=mean_ci(R[:,5]-q[:,5],10),pressure=mean_ci(R[:,8]-q[:,8],10)) for name,q in [('no_combo',U),('off',V),('nocert',J),('ablate',K)]}
 d['recurrence']=paired(list(zip(O[:,6]-R[:,6],R[:,7])),12);out['differences']=d
 ds=[]
 for mode in range(2):
  def unit(X):
   a,b=X[:,9+mode*2:11+mode*2].T;v=a.sum()/b.sum()
   return 1000*(v+(a-v*b)/b.mean())
  a=unit(O)-unit(R);ds.append(a);d['density'+str(mode)]=mean_ci(a,12)
 d['standardized']=mean_ci((ds[0]+ds[1])/2,12)
 w=[X[:,[10,12]].sum(0)/X[:,3].sum() for X in (O,R)]
 same=float(np.mean(w,axis=0)@np.mean(ds,axis=1));out['decomposition']=dict(weights=[x.tolist() for x in w],within=same,mix=d['density']['point']-same)
 # Effects of the investigation policy; one pair per independent stream.
 diff=V[:,1]-R[:,1]
 claimed=np.array([sum(l['decision']['value'][2] for b in u['arms'][0] for l in b['log'] if l['k']=='probe') for u in z])
 block=lambda arm:np.array([[sum(l['y'] is not None and not l['y'][2] for l in b['log']) for b in u['arms'][arm]] for u in z])
 actual=block(5)-block(0);assert np.array_equal(actual.sum(1),diff)
 byday={};cross=defaultdict(list)
 for u,gr in zip(z,grades):
  for a in gr['cf']:
   cross[str(gr['pressure'][a['e']])+('combo' if a['combo'] else 'single')].append(a['now']-a['ask'])
 out['policy_effect']=dict(full_sum=int(diff.sum()),block=actual.sum(0).tolist(),win=int((diff>0).sum()),tie=int((diff==0).sum()),lost=int((diff<0).sum()),largest=int(diff.max()),worst=int(diff.min()),leave_one_net=[float(diff.sum()-diff.max()),float(diff.sum()-diff.min())],forecast=claimed.sum(),mse=float(((diff-claimed)**2).mean()),zero=float((diff**2).mean()),by_point={k:[len(v),sum(v)] for k,v in cross.items()})
 out['direction_pass']=all(d[k]['point']>0 for k in ('early','whole','density','density0','density1','escape','pressure')) and d['steps']['point']>0 and d['recurrence']['point']>0;out['passed']=bool(out['direction_pass'] and out['rfl']['calibration']['passed'])
 return out
def ident(m):
 z=read('id_control');data=read('id_live')
 assert [x['r'] for x in z]==m['ident']==[x['r'] for x in data]
 c=Counter();a=Counter();control=[];oper=[]
 for x,d in zip(z,data):
  c['n']+=1;c['failed']+=x['failed'];a['n']+=1
  book=[];ledger(d['source'],3072,book=book);done=0
  for j,(b,g) in enumerate(d['rows']):
   ledger(b,1536,book=book)
   a['frozen']+=bool(b['frozen']);a['comparable']+=bool(b['strata'])
   a['mixed']+=bool(b['strata'] and b['strata'][-1][3] and sum(b['strata'][-1][2][::2]))
   assert b['commit']==bool(g)
   if g:
    assert len(g)==64
    done+=1;diff=int(np.diff(np.sum(g,0))[0]);oper.append([d['r'],j,diff]);a['positive']+=diff>=4;a['harm']+=diff<0
  a['roots']+=done>0;a['commits']+=done
  if 'nomination' not in x:continue
  who=np.argmax(np.sum(np.array(x['nomination'])[:,:,1],0))
  assert (x['choice'] or 0)==who
  if not who:continue
  c['nominated']+=1;ss=[]
  for j,b in enumerate(x['steps']):
   assert b['cost']==sum(k[0] for k in b['pair']+b['solo']+[b['entry']])<=1536
   cell=[0]*4;cell[b['pair'][0][1]*2+b['pair'][1][1]]=1
   ss.append([j+1,x['mu'],[1,b['solo'][0][1],1,b['solo'][1][1]],cell])
   post=recompute(ss,x['tau']);assert abs(post-b['post'])<1e-9
   if post>=.95:assert j+1==len(x['steps'])
  assert len(x['steps'])==5 or post>=.95
  assert len(x['validation'])==64
  diff=int(np.diff(np.array(x['validation'])[:,:,1].sum(0))[0])
  c['effective']+=diff>=4
  if post>=.95:
   c['cross']+=1;c['positive']+=diff>=4;c['harm']+=diff<0
   control.append([x['r'],len(ss),diff])
 return dict(repeated=dict(c),natural=dict(a),control_witness=control,operating_witness=oper)
def grains(manifest):
 data=read('grain_sample');g=read('grain')
 assert [u['r'] for u in data]==manifest['sig']
 scores=[]
 for k,keep in enumerate(((0,1,2),(0,2),(2,),(0,),())):
  N=h=f=0;w=0.
  for root in data:
   hist=defaultdict(list)
   for b,L in root['chunks']:
    groups=defaultdict(list)
    for a,y in L:
     groups[tuple(a[j] for j in keep)+tuple(a[3:])].append((y-b)/8)
    for tag,V in groups.items():
     N+=1;y=sum(V)/len(V);prev=hist[tag]
     if prev:
      a=sum(prev)/len(prev);h+=1
      f+=a*y<0 and min(abs(a),abs(y))>=.25
      w+=y*y-(y-a/2)**2
     prev.append(y)
  check=g['scores'][k];assert [check[t] for t in ['n','hits','flips']]==[N,h,f]
  scores.append((w-f)/N);assert abs(check['score']-scores[-1])<1e-10
 assert g['selected']==0
 return dict(g,physical=sum(u['cost'] for u in data))
def result():
 old=D.parent/'decoupled_rfl_v490'
 originals=json.loads((D/'old.sha').read_bytes())
 assert read('post')['folds'] and len(read('post')['folds'])==4
 fast=read('fastcheck')
 assert [q[0] for q in fast]==read('manifest')['wire'] and all(q[2]>0 for q in fast)
 assert all(hashlib.sha256((old/k).read_bytes()).hexdigest()==v for k,v in originals.items())
 checks=read('replay_check');assert [z[0] for z in checks]==read('manifest')['wire'] and all(n>0 for r,n in checks)
 locks=[verify(k) for k in ('stage0_lock','seal','open_dev','finish')];assert all(a<b for a,b in zip(locks,locks[1:]));m=read('manifest')
 for name in ('mechanism','memory','streams','challenge','admission'):
  assert (D/(name+'.json')).stat().st_mtime_ns<=locks[1]+1000000
 assert (D/'cg.json').stat().st_mtime_ns>=locks[2]-1000000
 for k,name in [('wire','wire'),('short_samples','fit'),('mechanism','mechanism'),('streams','streams'),('memory','memory'),('mg','mechanism'),('sg','streams'),('tg','memory'),('netval','netval')]:
  data=read(k);assert [z['r'] for z in data]==m[name],k
  if k in ('sg','tg','mg','netval','cg'):assert (D/(k+'.json')).stat().st_mtime_ns >=locks[2]-1000000
 fit=read('short_fit');assert sum(a['steps'] for a in read('short_samples'))==fit['physical'];assert all(u['pre'] and u['sealed'] and u['closed'] and u['frames'] and u['tie'][0]<.95 for u in read('wire'))
 dual=read('dual');assert [x['r'] for x in dual]==m['wire'] and all(min(x[k][0] for k in ('vs_a','vs_b','vs_o'))>=0 for x in dual)
 fit['granularity']=grains(m);net=audit_net(m);idcheck=ident(m);cal=checkcal();A=mech();B=memory();C=streams()
 C['net_validation']=net
 fit['horizon']=ha.check(m);fit['actions']=check_actions(m['values']);fit['inquiry_calibration']=read('quote')
 fit['delay']=factorial_audit.delayfit(read('delay_data'),read('delay'),m['delay'])
 net['stack']=read('post')['mix']
 C['checks']=dict(vs_off=C['ablations']['off']['whole']['point']>0,directions=C['direction_pass'],calibration=bool(C['rfl']['calibration']['passed'] and cal['rfl']['passed']),direct=net['mse']<net['zero'] and net['slope']>0,online=(C['online']['net']['point'] or 0)>0 and (C['online']['interpret']['point'] or 0)>0 and (B['paid_soft']['interpret']['point'] or 0)>0)
 C['independent_class_brier']={k:bool(cal['rfl'][k]['n'] and cal['rfl'][k]['brier']<cal['rfl'][k]['brier_raw']) for k in ('deploy','probe','transfer','once')}
 cc=C['rfl']['calibration']
 C['natural_class_brier']={k:bool(cc[k]['n'] and cc[k]['brier']<cc[k]['brier_raw']) for k in ('deploy','probe','transfer','once')}
 C['checks']['calibration'] &= all(C['independent_class_brier'].values()) and all(C['natural_class_brier'].values())
 C['passed']=all(C['checks'].values())
 assert all(m[k]==list(range(int(base*10**12),int(base*10**12)+n)) for k,base,n in [('wire',6110,8),('reprice',6124,384),('pilot',6129,96),('onpolicy',6128,512),('sig',6123,384),('strategy',6127,512),('fit',6120,1536),('supp',6121,2048),('fork',6125,1024),('netval',6126,96),('ident',6122,384),('cal',6132,960),('switch',6130,640),('delay',6131,512),('values',6133,768),('inq',6134,512),('horizon',6135,1024),('delayed',6136,2048),('mechanism',6140,768),('challenge',6141,4096),('memory',6150,512),('streams',6160,256)])
 screen=read('screen');sup=read('supp');assert [u['r'] for u in screen]==m['supp'][:len(screen)] and [u['r'] for u in sup]==[u['r'] for u in screen if u['tries'] and u['tries'][-1][-1]][:len(sup)]
 assert len(sup)==320 and all(len(a['y'])==16 and all(len(tape)==len(a['opts']) for tape in a['y']) for a in sup)
 retr=read('retrieval')
 assert all(v['updates']==1100 for v in retr.values()) and retr['rfl']['pairs']==retr['ordinary']['pairs']
 fit.update(supp_pairs=retr['rfl']['pairs'],supp_updates=1100,supp_tapes=16,supp_screen=len(screen),supp_count=len(sup),supp_cost=sum(u['cost'] for u in screen)+sum(u['steps'] for u in sup))
 for i in ('rfl','ordinary'):
  model=np.load(D/('short_'+i+'.npz'));assert sum(model[k].size for k in model.files)==fit['parameters']
 assert all(w['beta_tie'][0]<.95 for w in read('wire'))
 rfl,ordinary=[np.load(D/('short_'+k+'.npz')) for k in ('rfl','ordinary')]
 assert all(np.array_equal(rfl[k],ordinary[k]) for k in rfl.files if k.split('.')[0] not in ('aux','branch'))
 return dict(switch_validation=sa.proof(m['switch']),pricing=verify_rh(m),fastcheck=fast,v490_files=len(originals),replay_tests=sum(b for a,b in checks),status='STAGE0_PASS' if A['passed'] and B['passed'] and C['passed'] else 'STAGE0_NO_GO',ident=idcheck,dual=dual,wiring=read('wire'),fit=fit,locks=locks,calibration_validation=cal,mechanism=A,memory=B,learning=C,hashes={p.name:sha(p.name) for p in sorted(D.iterdir()) if p.suffix in ('.md','.py','.npz','.json','.cpp','.dll') and p.name not in ('README.md','RESULTS.json')})
if __name__=='__main__':
 r=result()
 if '--write' in sys.argv:
  payload=json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item())
  with (D/'RESULTS.json').open('x',encoding='utf8') as f:f.write(payload)
 if (D/'RESULTS.json').exists():assert json.loads(json.dumps(r,allow_nan=False,default=lambda x:x.item()))==read('RESULTS')
 print('VERIFIED',r['status'])
