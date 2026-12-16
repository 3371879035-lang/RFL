"""Decision-specific paired gains. No episode id, date, split, future score or private mode."""
import numpy as np, functools,json
from pathlib import Path
@functools.lru_cache(None)
def weights():
 f=Path(__file__).with_name('values.json')
 return {k:[np.asarray(w) for w in a] for k,a in json.loads(f.read_bytes()).items()} if f.exists() else None

def features(s,i,j,p,life,left,task,legacy):
 z=s['z'];n=s['net'];q=s['qs'][j]
 last=next(b for b in reversed(s['M']) if not b.get('censored'))
 u,v,y,t=last['summary'];hit=last['hit'];raw=last.get('repair_observed',-1)
 a,b=p[i],p[j];gap=b-a;combo=q[9]>=0
 up,down=n['trans'][j]
 if j in s['learned']:up,down=s['learned'][j][2:]
 series=last.get('seq');history=np.asarray(series) if series is not None else np.zeros((5,18))
 def empirical(k):
  w=z[k];count=w[0]
  return [np.log1p(count),w[1]/max(1,count),(w[3]+w[4])/max(1,2*count)]
 x=[1,y,u,v,t,hit,raw,last.get('local',0),int('defend' in s),a,b,gap,a*b,a*y,gap*y,
    life[i]/256,life[j]/256,(life[j]-life[i])/256,left/1536,
    j==legacy,i==s['old'],j==s['old'],q[6]<0,combo,s['qs'][i][9]>=0,
    np.log1p(len(p)),n['support'][j],n['repair'][j],n['support'][i],n['repair'][i],
    (1-a)*up,a*down,combo*gap,*empirical(i),*empirical(j),
    *n['prob'][j,:2],*n['prob'][i,:2],s['inherited'][j],s['parent'].get(j)==i,
    j in s['upstream'],int(s['upstream'].get(j,[None])[0]=='second'),j in s['awake'],
    *s['prognosis'].get(j,[0]*4),*s['joint_map'].get(j,[0]*5),
    history[:,13].min(),history[:,11].max(),history[:,12].mean(),history[-1,15],history[-1,17],
    u-n['prob'][i,0],v-n['prob'][i,1],y-a,(1-y)*gap*t,raw*gap,
    int('defend' in s and s['defend'][1]==j),int('defend' in s and s['defend'][1]==s['parent'].get(j))]
 if task=='reuse':
  for k in (i,j):
   h=s['credit'][k];mass=h[0];win=(h[1]+.5)/(mass+1)
   x.extend([mass,win,mass*(win-p[k]),mass*y,mass*gap,mass*(win-y),mass*(win-p[k])*gap])
 return list(map(float,x))
def estimate(task,x):
 beta,c=weights()[task]
 y=beta@x
 # Calibrate rescue and spoil independently before taking the difference.
 prob=np.clip(c[:,0]+c[:,1]*y,0,1)
 return float(prob[0]-prob[1]),prob.tolist()

@functools.lru_cache(None)
def horizon():
 f=Path(__file__).with_name('horizon.json')
 return {k:(np.asarray(w),np.asarray(c)) for k,(w,c) in json.loads(f.read_bytes()).items()} if f.exists() else None
def inputs(s,i,j,task,x,left):
 value,(rescue,harm)=estimate(task,x)
 earlier=s['upstream'].get(j)
 second=int(bool(earlier and earlier[0]=='second'))
 fresh=int(second and bool(s['M'][-1].get('upstream')) and s['M'][-1]['upstream'][0]==j)
 # No unobserved outcome used: timing is from the last episode; q prognosis is prospective.
 dt=(earlier[1]-earlier[2])/256 if earlier else 0.
 a,b=x[9:11];h=left/1536
 paid=int(s.get('asked',False))
 return x+[float(v) for v in [rescue,harm,value*h,h*x[11],h*h,x[1]*value,h*paid,paid,
          second,fresh,second*h,fresh*h,second*a,second*b,second*dt,second*x[4],second*value,
          *[second*u for u in s['prognosis'].get(j,[0]*4)],fresh*dt]]
def evaluate(task,x):
 w,c=horizon()[task];z=w@x;d=x[-14]
 y=c[:,0]+c[:,1]*z+d*(c[:,2]+c[:,3]*z)
 y[1:5]=np.clip(y[1:5],0,1)
 # A negative expected escape contrast is not bought with fewer, longer failures.
 return float(y[0] if y[1]>=y[2] else min(0,y[0])),y.tolist()

def arbitrate(s,p,risk,life,left,legacy_test):
 old=int(risk.argmin());i=s['ref']
 if not s['z'][i,0] or risk[i]>=2 or len(s['M'])<2:i=old
 # Without a usable receipt no new evidence enters the revision decision.
 latest=next(x for x in reversed(s['M']) if not x.get('censored'))
 allowed=lambda j:j!=i and risk[j]<2
 options={}
 if len(s['M'])>=2 and not s['M'][-1].get('censored') and s['z'][i,0]:
  def add(j,kind):
   if allowed(j):options[int(j)]=('revise',kind)
  add(old,'direct')
  if legacy_test:add(legacy_test[1],'challenger')
  # Complementary hypothesis participates in the deployment itself, not only in inquiry.
  menu=[j for j in s['joint_map'] if allowed(j) and not s['z'][j,0]]
  if menu:add(max(menu,key=lambda k:s['joint_map'][k][-1]),'chain')
  for j in s['upstream']:add(j,'upstream')
 # A distinct remapped challenger must earn a positive value, not an automatic prior boost.
 credit=s['credit'];idx=np.flatnonzero(credit[:,0]>0)
 idx=[int(j) for j in idx if allowed(j) and j not in options]
 if idx:
  def quality(j):return (p[j]+credit[j,1])/(1+credit[j,0])
  options[max(idx,key=quality)]=('reuse','historical')
 if not options:return old,legacy_test,None
 taskrows=[]
 for j,(task,source) in options.items():
  x=features(s,i,j,p,life,left,task,old)
  if 'train_records' in s:
   s['train_records'].append([task,source,s['qs'][i],s['qs'][j],x])
  else:
   if horizon() is None:
    score,prob=estimate(task,x);detail=[]
   else:
    x=inputs(s,i,j,task,x,left)
    score,detail=evaluate(task,x);prob=detail[1:3]
   taskrows.append([j,task,source,x,prob,score,detail])
 if not taskrows:return old,legacy_test,None
 j,task,source,x,prob,score,detail=max(taskrows,key=lambda u:u[5])
 pick=j if score>0 else i
 # Map paired net escape to a per-step equivalent at common incumbent exposure.
 # Preserve a priced outside option, prevent unpriced fallback via argmin.
 stay=risk[i];risk[:]=np.maximum(risk,np.nextafter(stay,np.inf));risk[i]=stay
 if pick!=i:
  exposure=left if horizon() is not None else 256*p[i]+life[i]*(1-p[i])
  risk[j]=max(0.,stay-score/max(1.,exposure))
  if risk[i]==risk[j]:risk[i]=np.nextafter(risk[j],np.inf)
 assert int(risk.argmin())==pick
 trace=dict(outcomes=[u[6] for u in taskrows],base=old,ref=i,pick=pick,winner=source,bids=[[u[0],u[1],u[2],u[4],u[5]] for u in taskrows])
 return pick,[i,j,[1,x[1],task,*x],score,bool(score>0)],trace
