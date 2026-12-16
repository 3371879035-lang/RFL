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
   score,prob=estimate(task,x);taskrows.append([j,task,source,x,prob,score])
 if not taskrows:return old,legacy_test,None
 j,task,source,x,prob,score=max(taskrows,key=lambda u:u[-1])
 pick=j if score>0 else i
 # Map paired net escape to a per-step equivalent at common incumbent exposure.
 # Preserve a priced outside option, prevent unpriced fallback via argmin.
 stay=risk[i];risk[:]=np.maximum(risk,np.nextafter(stay,np.inf));risk[i]=stay
 if pick!=i:
  exposure=256*p[i]+life[i]*(1-p[i])
  risk[j]=max(0.,stay-score/max(1.,exposure))
  if risk[i]==risk[j]:risk[i]=np.nextafter(risk[j],np.inf)
 assert int(risk.argmin())==pick
 trace=dict(base=old,ref=i,pick=pick,winner=source,bids=[[u[0],u[1],u[2],u[4],u[5]] for u in taskrows])
 return pick,[i,j,[1,x[1],task,*x],score,bool(score>0)],trace
