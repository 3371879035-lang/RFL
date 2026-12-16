"""Unified controller. Kernel identifiers stay in the runner, not the learner."""
from brain484 import *
from evidence484 import joint_post,history_info,marginal
import retrieve484
from geometry484 import geometry
from net484 import arrays,predict_net
H=1536
def blank():return dict(repairs={},reach={},commit=None,local={},tab={},context=None,book=[],cert=None,nom=[],epoch=0)

def key(q):
 # transfer operation family, not absolute coordinates
 return (q[6],q[9],*q[12:])
def loc(q):
 return tuple(k for k in key(q) if 16<=k<=18)
def anchor(qs,src):
 if src is None or src[6]<0:return 0
 match=[i for i,q in enumerate(qs) if key(q)==key(src)]
 if not match:return 0
 return min(match,key=lambda i:site_dist(qs[i][4:6],src[4:6]))
@functools.lru_cache(None)
def posterior(counts):
 # Cells 00,01,10,11. Same numerical integration grid for every arm.
 arr=np.random.default_rng(484).dirichlet(np.array(counts)+.5,8192);d=arr[:,1]-arr[:,2]
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def calibrated(g,p,k):
 if g is None:return np.asarray(p)
 a,b=g[k];l=np.log(np.clip(p,.0001,.9999)/np.clip(1-np.asarray(p),.0001,.9999));return sig(a+b*l)

@functools.lru_cache(None)
def beta(c):
 n,x,m,y=c;g=np.random.default_rng(484)
 d=g.beta(y+.5,m-y+.5,8192)-g.beta(x+.5,n-x+.5,8192)
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def rate(p,d):return (1-p)/np.maximum(1,256*p+(1-p)*d)
from granularity import signature
def init(v,qs,role,m,g,di=None):
 if di is None:di=divergence(v,qs)

 old=anchor(qs,m['commit'])
 return dict(reach={},goals={},info={},learned={},joint_map={},v=v,role=role,qs=list(qs),ds=[desc(v,q,v,k) for q,k in zip(qs,di)],di=di[:],groups=[(0,*k) for k in di],sign=[signature(v,q,k) for q,k in zip(qs,di)],event=hazard(v),old=old,ref=old,g=g,m=m,M=[],z=np.zeros((len(qs),5)),local={k:np.array(u)*min(1,2/max(1,u[0])) for k,u in m['local'].items()},pairs={},seen=False,steps=0)

def extend(s,i,raw):
 one=s['qs'][i];z,allnew=raw;new=[q for q in allnew if q not in s['qs']]
 if not new:return []
 ds=batchdesc(s['v'],z,one,new,allnew);u=predict(s['role'],[u for u in s['M'] if not u.get('censored')],np.vstack([s['ds'][i],ds]),0)
 # Top learned responses to the newly observed failure. May also retain the first intervention alone.
 rank=rate(u['prob'][1:,2],256*u['dur'][1:])
 e=s['event'];partial=e and localtime(z,e)<0 and z['n']>e[0]+8 and s['M'][-1]['hit']
 if partial:
  cf=retrieve484.counter(s['v'],new)
  fac,pp,dd,rf=retrieve484.score(s['role'],s['M'][-1],ds,np.c_[geometry(z,new,allnew),cf],u['prob'][1:,2],u['dur'][1:])
  # Rank by rescue with independent activation; no artificial success bonus at deployment.
  rank=rate(calibrated(s['g'],pp,'deploy'),256*dd)
  rank=np.lexsort((rank,-fac[:,4])).argsort()
  s['factor_record']=fac.tolist()
 limit=128 if partial else 12
 # reserve a representative per distinct first behaviour, fill by learned rank
 order=[];groups=set();defer=[]
 for k in np.argsort(rank):
  g=allnew[new[k]]
  if g not in groups and len(order)<limit:order.append(k);groups.add(g)
  else:defer.append(k)
 order.extend(defer[:limit-len(order)])
 for j in order:
  q=new[j];di=allnew[q];s['di'].append(di);s['groups'].append((len(s['M']),*di));s['sign'].append(signature(z,q,di))
 for j in order:
  idx=len(s['qs'])
  if new[j][9]>=0:s['goals'][idx]=z['path'][-1]
  if partial:
   s['joint_map'][idx]=fac[j].tolist();s['info'][idx]=rf[j].tolist()
  if partial:s['learned'][len(s['qs'])]=(float(pp[j]),float(dd[j]))
  s['qs'].append(new[j]);s['ds'].append(ds[j].tolist())
 s['z']=np.vstack([s['z'],np.zeros((len(order),5))])
 return [new[j] for j in order]
def diagnostic(s,i,z,obs):
 q=s['qs'][i]
 if q[9]<0:return None
 one=setedit(q,q[4:7]);first=divergence(z,[one])[0][0]
 obs['local']=int(first>=0)
 target=s['goals'].get(i)
 site=localtime(z,[0,*target]) if target is not None else None
 danger=hazard(z)
 # target is the public terminal patch of the previous A trajectory.
 status='unreached' if first<0 else 'unknown_anchor' if target is None else 'danger_persists' if site>=0 else 'resolved_escape' if z['y'][2] else 'resolved_other_danger' if danger else 'resolved_caught'
 if first>=0 and site is not None:obs['repair_observed']=int(site<0)
 later=next((int(t) for t in pressure(z) if t>=first and (target is None or site_dist(z['path'][t],target)>3)),None) if first>=0 else None
 if status.startswith('resolved') and not z['y'][2]:status='resolved_other_danger' if later!=None else 'resolved_caught'
 return dict(later=later,first=first,goal=target,at=site,danger=danger,terminal=z['path'][-1],status=status,pred=s['info'].get(i))
def reach_state(s,i):
 x=s['reach'].get(i,[0,0]);h=s['m']['reach'].get(s['sign'][i],[0,0])
 p,f=s['info'].get(i,[float(s['net']['support'][i]),.5])
 n,k=s['m']['repairs'].get(s['sign'][i],(0,0))
 return (2*p+x[1]+h[1])/(2+x[0]+h[0]),(2*f+k)/(2+n)
def ingest(s,i,a,raw=()):
 if a is None:return []
 if s['role']=='scalar':a=hide(a);raw=()
 s['M'].append(a);q=s['qs'][i];u,v,y,t=a['summary']
 if q[9]>=0:
  counts=s['reach'].setdefault(i,[0,0]);counts[0]+=1;counts[1]+=a['local']
  if not a['local']:
   a['censored']=True
   return []
  if 'repair_observed' in a:
   tag=s['sign'][i];n,k=s['m']['repairs'].get(tag,(0,0))
   s['m']['repairs'][tag]=(n+1,k+a['repair_observed'])
 s['z'][i]+=[1,y,(1-y)*t,u,v]
 if q[6]<0 or a['hit'] or a['local']:s['local'][loc(q)]=s['local'].get(loc(q),np.zeros(3))+[1,u,v]
 if i==s['old'] and a['hit']:s['seen']=True
 return extend(s,i,raw) if raw and not y else []
def estimate(s):
 ref=s['ref'];z=s['z'];m=s['m'];qs=s['qs'];net=predict(s['role'],[u for u in s['M'] if not u.get('censored')],s['ds'],ref);s['net']=net
 pr=net['prob'][:,2].copy();a=z.copy()
 if m['context'] is not None:
  h=history([s['M'][0]])[0];sim=np.exp(-4*np.abs(h-m['context']).mean())
 for j,q in enumerate(qs):
  rec=m['tab'].get(s['sign'][j]) if j else None
  if rec is not None:
   vec,feat=rec;similar=np.exp(-5*np.mean(np.abs(feat-s['ds'][j])))
   a[j]+=vec*(sim*similar*net['support'][j]/max(1,vec[0]))
  evidence=s['local'].get(loc(q))
  if s.get('sampling',False) and evidence is not None and q[6]>=0:pr[j]+=.1*(evidence[1:]-evidence[0]*net['prob'][j,:2]).mean()/(2+evidence[0])
 # The distinct continuation is retained. Share only soft contrary experience.
 grouped={}
 for j,group in enumerate(s['groups']):
  if j and z[j,0]>z[j,1]:
   grouped.setdefault(group,[]).append(j);grouped.setdefault(s['sign'][j],[]).append(j)
 inherited=np.zeros(len(qs))
 for j,q in enumerate(qs):
  if not j:continue
  ids=set(grouped.get(s['groups'][j],[])+grouped.get(s['sign'][j],[]))
  for k in ids:
   if k!=j and not z[j,0]:
    sim0=np.exp(-6*np.mean(np.abs(np.subtract(s['ds'][j],s['ds'][k]))))
    w=.5*sim0/max(1,len(ids))/max(1,z[k,0])
    a[j]+=w*z[k];inherited[j]+=w*(z[k,0]-z[k,1])
  if s.get('sampling',False) and m['cert']==s['sign'][j]:pr[j]+=.025*(1-pr[j])
 s['inherited']=inherited
 # For a fresh second stage the repair-conditioned ranker replaces the coarse prior.
 duration=net['dur'].copy()
 for j,(prob,life) in s['learned'].items():
  pr[j]=prob;duration[j]=life
 # Confirmed contrasts update the appropriate action prior only; never pool default trials.
 frozen=s.get('frozen')
 if frozen and m['book']:
  ep,j,mu,tau=frozen
  tag=(s['sign'][s['old']],s['sign'][j])
  prev=[row for h,row in m['book'] if h==tag and row[0]>ep]
  if prev:
   _,offset=history_info(prev,tau)
   pr[j]+=offset*net['support'][j]
 pr=np.clip(pr,.002,.998);strength=1+net['support']
 count=strength+a[:,0];p=(strength*pr+a[:,1])/count
 dur=np.clip(256*(strength*(1-pr)*duration+a[:,2])/np.maximum(.00001,count*(1-p)),2,256)
 # Reach-only revision shrinks the intervention contrast toward A, not toward failure.
 if s['reach'] or m['reach']:
  ids={tuple(q[:7]):k for k,q in enumerate(qs) if q[9]<0}
  for i,q in enumerate(qs):
   if q[9]<0 or not(i in s['reach'] or s['sign'][i] in m['reach']):continue
   j=ids.get(tuple(q[:7]))
   if j is None:continue
   h=s['m']['reach'].get(s['sign'][i],[0,0]);n,x=s['reach'].get(i,[0,0])
   weight=(2+h[1]+x)/(2+h[0]+n)
   p[i]=p[j]+weight*(p[i]-p[j]);dur[i]=dur[j]+weight*(dur[i]-dur[j])
 return count,p,dur
def choose(s,left):
 cnt,p,dur=estimate(s);g=s['g'];z=s['z'];old=s['old'];remap=s['m']['commit'] is not None and s['qs'][old][6]>=0
 classes=['transfer' if val==0 and ((j==old and remap) or (s['qs'][j][6]>=0 and s['sign'][j] in s['m']['tab'])) else 'once' if val==1 else 'deploy' for j,val in enumerate(z[:,0])]
 if g:
  a,b=np.array([g[k] for k in classes]).T;raw=p.clip(.0001,.9999);adj=sig(a+b*np.log(raw/(1-raw)))
 else:adj=p.copy()
 risk=rate(adj,dur);best=int(risk.argmin())
 cls=classes.copy();ps=adj.copy()
 probe=calibrated(g,p,'probe')
 for i in range(len(cnt)):
  if i!=best and cls[i]=='deploy':cls[i]='probe';ps[i]=probe[i]
 # One-action lookahead. No term for obtaining a certificate.
 diff=np.minimum.reduce([dur-2,256-dur,.55*dur]);f=cnt*(1-ps);alt=np.where(np.arange(len(p))==best,np.partition(risk,1)[1] if len(risk)>1 else risk[0],risk[best]);loss=np.zeros(len(p))
 for y,L,w in [(1,256,ps),(0,dur-diff,(1-ps)/2),(0,dur+diff,(1-ps)/2)]:
  d=dur if y else (f*dur+L)/(f+1);nxt=rate((cnt*ps+y)/(cnt+1),d)
  loss+=w*((1-y)*(left>=L)+np.maximum(0,left-L)*np.minimum(nxt,alt))
 # Only the learnable improvement over a no-update deployment has information value.
 plain=(1-ps)*(left>=dur)+(np.maximum(0,left-256)*ps+np.maximum(0,left-dur)*(1-ps))*risk[best]
 learn=np.clip(s['net']['support']/(1+s['inherited']),0,1); 

 learn[best]=1
 loss+=np.maximum(plain-loss,0)*(1-learn)
 buy=int(loss.argmin()) if left>=256 else best
 return dict(risk=risk,raw=p,p=ps,adj=adj,dur=dur,loss=loss,best=best,buy=buy,classes=cls)

def confirm_plan(s,d,left,visits,frozen,logs):
 if not frozen or left<256 or not visits:return None
 if s['m']['cert']==s['sign'][s['old']] and d['best']==s['old'] and not s['z'][s['old'],0]-s['z'][s['old'],1]:return None
 nom,j,mu,tau=frozen;i=s['old'];m=s['m']
 tag=(s['sign'][i],s['sign'][j]);prev=[b for h,b in m['book'] if h==tag and b[0]>nom]
 p=d['adj'];r=d['risk'];dur=d['dur'];base=r.min()
 def ct(k):
  w=[u for u in logs if u['i']==k and u['k'] not in ('entry','review') and u['left']>=256]
  return len(w),sum(u['y'][2] for u in w)
 n,x=ct(i);l,y=ct(j);cells=s['pairs'].get(j,[])
 # One minimal paired unit or balance an existing observation; replan after observing.
 if any(u.get('diagnostic') and u['diagnostic']['first']<0 and u['i'] in (i,j) for u in logs):return None
 if cells or min(n,l):
  now=joint_post(prev+[[m['epoch'],mu,[n,x,l,y],cells]],tau)
  if now>=.95:return None
 ids=(i,j) if cells or n==l else ((j,) if n>l else (i,))
 if left<len(ids)*256:return None
 v,bias=history_info(prev,tau)
 support=s['net']['support'][j]
 # Future recurrence inferred only from actual opportunities (matched entry menus).
 eligible=sum(a in menu and b in menu for menu in m.get('menus',[]) for a,b in [tag])
 recur=(1+eligible)/(2+len(m.get('menus',[])))
 # survival of applicability discounted for history changes, no access to the mode flag.
 drift=np.mean(abs(history([s['M'][0]])[0]-m['context'])) if m['context'] is not None else 0.
 uses=sum(recur*support*np.exp(-drift*k) for k in range(1,visits+1))
 remaining=uses*H
 cost=sum(max(0,r[h]-base)*(p[h]*256+(1-p[h])*dur[h]) for h in ids)
 # Approximate one-step EVSI on risk differential, with random context effects.
 # Predictive variance of updated posterior mean = prior variance minus expected posterior variance.
 noise=sum(p[h]*(1-p[h]) for h in (i,j))
 v=min(v,noise) # information cannot exceed the predictive variance of independent probe outcomes
 paired=sum(cells)+min(n,l)
 strength=noise+tau*tau
 sigma=v/(np.sqrt(strength+v*(paired+1))*np.sqrt(1+paired*v/strength))
 scale=np.mean([256/(p[h]*256+(1-p[h])*dur[h])**2 for h in (i,j)])
 sd=max(1e-10,sigma*scale)
 import math
 gap=max(0,r[j]-base);z=gap/sd
 gain=remaining*(sd*math.exp(-.5*z*z)/math.sqrt(2*math.pi)-.5*gap*math.erfc(z/math.sqrt(2)))
 # Expected avoided repeat-testing regret; cap by observed prior spending on this precise comparison.
 expense=m.get('spent',{}).get(tag,0.)/max(1,eligible)
 saved=uses*expense/(1+paired)
 # current tests consume time now, with no immediate provisional deployment bonus
 fee=sum((p[h]*256+(1-p[h])*dur[h]) for h in ids)
 if remaining<=fee:return None
 if gain+saved>cost:return ids,float(gain+saved-cost),len(ids),[float(a) for a in (remaining,sd,gap,cost,saved,fee,visits,eligible,recur,support,drift,expense,paired)]
 return None
@functools.lru_cache(192)
def observed(c,t,q,cap):
 return roll(c,t,q,cap,receipt=True)
@functools.lru_cache(192)
def proposal(c,t,q,cap):
 return candidates(observed(c,t,q,cap),q)
def start(v,q,role,m,cal):
 d=candidates(v,q) if role!='fixed' else {};qs=[q]+list(d)
 src=m['commit']
 if src and src[9]>=0:
  one=anchor(qs,setedit(q,src[4:7]));compatible=[u for u in expand(qs[one],atoms(v)) if key(u)==key(src)]
  if compatible:
   active=screen(v,compatible)
   if active:
    item=min(active,key=lambda u:site_dist(u[7:9],src[7:9]));qs.append(item);d[item]=active[item]
 if role=='fixed':qs=[q]
 return init(v,qs,'ordinary' if role=='fixed' else role,m,cal,[(-1,-1)]+list(d.values()))
@functools.lru_cache(None)
def gate():
 model=arrays(read('direct.json'))
 if (D/'post.json').exists():model['post']=read('post.json')['folds']
 return model
def targeted(s,d):
 # Candidate whose success would most strongly test a *specific* complementary-rescue prediction.
 # Compare an actual paid test to immediately deploying best. No bonus in subsequent risk.
 options=[j for j in s['joint_map'] if not s['z'][j,0] and j!=d['best']]
 if not options:return None
 def merit(j):
  p,f=reach_state(s,j)
  # Reduction in Bernoulli Gini uncertainty after observing the trigger-conditioned
  # repair indicator under a two-pseudocount prior. Weight by relevance to strict rescue.
  gain=f*(1-f)/(3+s['m']['repairs'].get(s['sign'][j],(0,0))[0])**2
  return (p*gain*s['joint_map'][j][-1],-d['loss'][j])
 return max(options,key=merit)
def challengers(s,d):
 idx={}
 for j in np.argsort(d['loss']):
  if j!=d['best']:idx.setdefault(int(s['qs'][j][9]>=0),int(j))
 u=targeted(s,d)
 if u is not None:idx[1]=u
 return list(idx.values())
def candidate(s,d,left,j):
 i=d['best']
 n=s['net'];q=s['qs'][j];last=next(u for u in reversed(s['M']) if not u.get('censored'));seq=np.asarray(last['seq']) if last['seq'] is not None else np.zeros((5,18))
 p=d['p'];k=d['dur'];gap=(d['risk'][j]-d['risk'][i])*left;rate0=left*d['risk'][i];val=d['loss'][i]-d['loss'][j]
 x=[left/H,p[i],p[j],k[i]/256,k[j]/256,gap,rate0,val,n['support'][j],n['repair'][j],s['inherited'][j],int(q[-1]>=0),int(q[6]>=28),int(bool(s['event'])),len(s['M'])/8,*last['summary'],seq[:,11].max(),seq[:,12].mean(),seq[:,13].mean(),seq[:,15].mean(),s['z'][j,0],s['z'][i,0],gap*rate0,p[j]*k[j]/256,val*rate0]
 first=s['M'][0];a=s['di'][j];b=s['di'][i]
 fresh=int(not any(k!=j and s['groups'][k]==s['groups'][j] and s['z'][k,0] for k in range(len(s['qs']))))
 difficulty=1-first['summary'][3]
 novel=int(a!=b and a[0]>=0)
 combo=int(q[9]>=0)
 prior=s['m']['context'];h=history([first])[0];shift=0 if prior is None else np.mean(np.abs(h-prior))
 x[11]=combo
 x.extend([fresh,novel,last['hit'],last['k']/256,abs(a[0]-b[0])/256,shift,difficulty,*first['summary'][:3],int(first['summary'][:3]!=last['summary'][:3]),left%256/256,p[j]-p[i],(k[j]-k[i])/256])
 x.extend([combo*t for t in (p[j]-p[i],gap,difficulty,left/H,novel,fresh,shift)])
 fac=s['joint_map'].get(j,[0.]*5)
 # Reuse affects the expected marginal value of another probe, never erases new evidence.
 rec=s['m']['tab'].get(s['sign'][j]);exposure=0 if rec is None else float(rec[0][0])
 x.extend([*fac,float(j in s['joint_map']),float(s['sign'][j]==s['m']['cert']),np.log1p(exposure),s.get('visits',0)/7])
 c0=1+n['support'][j]+s['z'][j,0]
 winrisk=float(rate((c0*d['adj'][j]+1)/(c0+1),k[j]))
 potential=max(0,d['risk'][i]-winrisk)*max(0,left-256)
 x.extend([potential,fac[-1]*potential,fac[3]*potential,potential*p[j]])
 reach,repair=reach_state(s,j)
 known=int(rec is not None);changed=int(not known and any(k[3:]==s['sign'][j][3:] for k in s['m']['tab'] if len(k)>1))
 x.extend([reach,repair,reach*repair*(1-repair)/(3+s['m']['repairs'].get(s['sign'][j],(0,0))[0])**2,known,changed])
 return j,list(map(float,x))
def offers(s,d,left,mode):
 picks=[]
 for other in challengers(s,d):
  if mode=='single' and s['qs'][other][9]>=0:continue
  _,x=candidate(s,d,left,other)
  picks.append(dict(x=x,candidate=other,value=predict_net(gate(),x,False)))
 if not picks:return None
 winner=max(picks,key=lambda k:k['value'][2])
 winner['pilot']=winner['value'][2]
 if 'post' in gate():winner['value']=predict_net(gate(),winner['x'])
 return winner
def freeze(s,m):
 # nominate once at block exit. Next encounter: instantiate before any confirmation actions.
 sig=s['sign'];old=s['old'];ds=np.array(s['ds']);cnt=len(ds)
 choices=[]
 for epoch,pair,feature in reversed(m['nom']):
  if epoch>=m['epoch'] or pair[0]!=sig[old]:continue
  matches=[k for k in range(cnt) if sig[k]==pair[1]]
  if matches:
   j=min(matches,key=lambda k:np.abs(ds[k]-feature).mean())
   net=predict(s['role'],s['M'],ds,old)
   mu=float(net['delta'][j,2]);choices.append((mu*net['support'][j], [epoch,j,mu,float(head(s['role'])['tau'])]))
 if choices:return max(choices,key=lambda x:x[0])[1]
 return None
def policy(c,role,m,cal,budget=H,visits=0,mode='live',swap=None,snap=None,draw=None,forced=None,offset=0):
 decision=None
 if not snap:m['epoch']+=1
 epoch=m['epoch']

 if snap:
  s,logs,j,frozen=snap;v=s['v'];m=s['m'];epoch=m['epoch']
 else:
  q=incumbent(c);v=observed(c,0,q,256);s=start(v,q,role,m,cal);logs=[];j=0
 s['visits']=visits;s['sampling']=False;old=s['old'];src=m['commit']
 def take(i,k,t,d=None,z=None):
  q=s['qs'][i];left=budget-s['steps']
  if z is None:z=observed(c,t+offset,q,min(left,256))
  hit=divergence(z,[s['qs'][0]])[0][0] if i else -1
  row=dict(k=k,i=i,t=t,n=z['n'],y=z['y'],rh=hit,left=left,mem=len(s['M']))
  if d:
   net=s['net'];row.update(decision=decision,cl=d['classes'][i],raw=float(d['raw'][i]),prob=float(d['p'][i]),best=d['best'],voi=float(d['loss'][d['best']]-d['loss'][i]),ref=s['ref'],delta=net['delta'][i].tolist(),change=net['change'][i].tolist(),inherit=float(s['inherited'][i]),act=float(net['support'][i]),repair=float(net['repair'][i]),pointer=int(net['pointer'][i].argmax()))
  if z['y'] is not None:
   a=encode(v,z,q);a['hit']=int(hit>=0);a['local']=int(q[9]>=0 and divergence(z,[setedit(q,q[4:7])])[0][0]>=0)
   row['diagnostic']=diagnostic(s,i,z,a)
   row['new']=ingest(s,i,a,(z,proposal(c,t+offset,q,min(left,256))) if k!='entry' and not z['y'][2] and role not in ('fixed','scalar') and q[-1]<0 else ());row['fact']=digest(a)
  logs.append(row);s['steps']+=z['n'];return z
 if not snap:
  take(0,'entry',0,z=v)
  frozen=freeze(s,m) if role!='fixed' and mode!='soft' else None;s['frozen']=frozen
 while s['steps']<budget:
  left=budget-s['steps']
  if role=='fixed':j+=1;take(0,'deploy',100+j);continue
  d=choose(s,left);best=d['best'];i=best
  if draw is not None and j==draw and left>=256 and len(s['qs'])>1:return (s,logs,j,frozen),d
  j+=1;decision=None
  review=confirm_plan(s,d,left,visits,frozen,logs) if mode not in ('fit','nocert') and forced is None else None
  if forced is None and left>=256 and len(s['qs'])>1 and mode not in ('fit','off') and not any(u['k']=='probe' or u['t']==swap for u in logs):
   if mode=='collect':
    opts=challengers(s,d)
    if opts:
     other=random.Random(seed(*c,j,'draw')).choice(opts)
     _,x=candidate(s,d,left,other)
     decision=dict(x=x,candidate=other,value=[0.,0.,1.])
   else:decision=offers(s,d,left,mode)
  ask=decision['value'][2] if decision and mode!='off' else 0.
  if review and review[1]>max(0,ask):
   ids,val,needed,info=review;decision=None
   if len(ids)==2:
    a=take(old,'review',100+j,d);b=take(ids[1],'review',100+j,d);s['pairs'].setdefault(ids[1],[0]*4)[2*a['y'][2]+b['y'][2]]+=1
   else:take(ids[0],'verify',100+j,d)
   logs[-1].update(confirm_value=val,reserve=needed,info=info,competing=ask);i=ids[-1]
  else:
   if forced is not None:i=forced;forced=None
   elif decision:
    other=decision['candidate']
    if ask>0:i=other
    if swap==100+j:i=best if i==other else other
   take(i,'deploy' if i==best else 'probe',100+j,d)
  if not s['M'][-1].get('censored'):s['ref']=i
 if role=='fixed':return dict(opts=s['qs'],held=0,log=logs,encoded=len(s['M']))
 d=choose(s,H);mask=s['z'][:,0]>0;mask[old]=True;held=int(np.argmin(np.where(mask,d['risk'],np.inf)))
 # Comparable stratum = this reset scene only, private iid tapes, predictable assignments.
 # Old and candidate must be physically exercised; paired tapes never enter Beta.
 def tally(i):
  rows=[l for l in logs if l['i']==i and l['y'] and l['k']!='review' and l['left']>=256]
  return len(rows),sum(l['y'][2] for l in rows)
 ct=(*tally(old),*tally(held));paired=s['pairs'].get(held)
 post=marginal(ct,tuple(paired)) if paired else beta(ct)
 def actual(i):
  a=[l for l in logs if l['i']==i and l['y'] and l['left']>=256]
  return sum(1-l['y'][2] for l in a)/max(1,sum(l['n'] for l in a))
 qs=s['qs'];changed=held!=old
 sk=(s['sign'][old],s['sign'][held])
 strata=[];joint=0.;test=None
 if frozen:
  nom,idx,mu,tau=frozen
  def independent(k):
   v=[l for l in logs if l['k'] in ('deploy','probe','verify') and l['left']>=256 and l['i']==k]
   return len(v),sum(l['y'][2] for l in v)
  eligible=(*independent(old),*independent(idx));cells=s['pairs'].get(idx,[])
  if not any(l.get('diagnostic') and l['diagnostic']['first']<0 and l['i'] in (old,idx) for l in logs) and (cells or min(eligible[::2])):
   tag=(s['sign'][old],s['sign'][idx]);unit=[epoch,mu,eligible,cells]
   m['book'].append((tag,unit))
   strata=[u for h,u in m['book'] if h==tag and u[0]>nom]
   joint=joint_post(strata,tau);test=idx
 def cost(i):
  ll=[l for l in logs if l['k']!='entry' and l['i']==i and l['left']>=256]
  return sum(1-l['y'][2] for l in ll)/max(1,sum(l['n'] for l in ll))
 commit=bool(test==held and joint>=.95 and d['risk'][held]<=d['risk'][old] and cost(held)<=cost(old))
 # Also freeze the best physically tried alternative when the incumbent survives.
 # A held challenger gets priority; use a prior nomination only on subsequent resets.
 if not changed:
  tested=[k for k in range(len(qs)-sum(len(l.get('new',[])) for l in logs)) if k!=old and s['z'][k,0] and s['sign'][old]!=s['sign'][k]]
  if tested:
   runner=min(tested,key=lambda k:d['risk'][k])
   pair0=(s['sign'][old],s['sign'][runner])
   if not any(tag==pair0 for _,tag,_ in m['nom']):m['nom'].append((epoch,pair0,s['ds'][runner]))
 if changed and sk[0]!=sk[1] and not any(k==sk for _,k,_ in m['nom']):m['nom'].append((epoch,sk,s['ds'][held]))
 if commit:
  m['commit']=qs[held];m['cert']=sk[1]
 elif src is None:m['commit']=qs[old]
 m['local']=s['local'];m['context']=history([s['M'][0]])[0]
 tab={k:(v*.5,h) for k,(v,h) in m['tab'].items()}
 for i,q in enumerate(qs):
  if i and s['z'][i,0]:
   vec,h=tab.get(s['sign'][i],(np.zeros(5),None));tab[s['sign'][i]]=(vec+s['z'][i],np.array(s['ds'][i]))
 for k,(n,x) in s['reach'].items():
  sig=s['sign'][k];a,b=m['reach'].get(sig,(0,0));m['reach'][sig]=[n+a,x+b]
 m.setdefault('menus',[]).append(set(s['sign'][:len(qs)-sum(len(l.get('new',[])) for l in logs)]))
 for l in logs:
  if l['k']=='probe':
   tag=(s['sign'][old],s['sign'][l['i']]);sp=m.setdefault('spent',{})
   sp[tag]=sp.get(tag,0.)+max(0,(1-l['y'][2])-l['n']*d['risk'][held])
 m['tab']=tab
 rev=bool(src and qs[old][6]>=0 and qs[held][1:]!=qs[old][1:] and s['seen'] and s['z'][held,0])
 return dict(opts=qs,nominations=[k for e,k,_ in m['nom'] if e==epoch],epoch=epoch,frozen=frozen,initial_count=len(s['qs'])-sum(len(l.get('new',[])) for l in logs),signatures=s["sign"],groups=s["groups"],sk=sk,strata=strata,joint=joint,old=old,held=held,src=src,commit=commit,durable=m['commit'],state='Committed' if commit else ('Provisional' if changed else 'Trial/retain'),rev=rev,seen=s['seen'],pairs=s['pairs'],post=post,ct=ct,risks=d['risk'].tolist(),local={str(k):v.tolist() for k,v in s['local'].items()},log=logs,encoded=len(s['M']))
