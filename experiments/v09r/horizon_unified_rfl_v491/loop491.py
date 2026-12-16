"""Unified controller. Kernel identifiers stay in the runner, not the learner."""
from brain491 import *
import delaymodel491 as delay
import routing491 as routes
from choice491 import future_x,timing,screen_winner,model as selected_model
from evidence491 import joint_post,history_info,marginal
import retrieve491
from geometry491 import geometry
from net491 import arrays,predict_net
H=1536
def blank():return dict(conditional={},dormant=set(),reach={},commit=None,local={},tab={},context=None,book=[],cert=None,nom=[],epoch=0)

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
 arr=np.random.default_rng(491).dirichlet(np.array(counts)+.5,8192);d=arr[:,1]-arr[:,2]
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def calibrated(g,p,k):
 if g is None:return np.asarray(p)
 a,b,c=g[k];l=np.log(np.clip(p,.0001,.9999)/np.clip(1-np.asarray(p),.0001,.9999));return sig(a+np.minimum(l,0)*b+np.maximum(l,0)*c)

@functools.lru_cache(None)
def beta(c):
 n,x,m,y=c;g=np.random.default_rng(491)
 d=g.beta(y+.5,m-y+.5,8192)-g.beta(x+.5,n-x+.5,8192)
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def rate(p,d):return (1-p)/np.maximum(1,256*p+(1-p)*d)
from granularity import signature
def init(v,qs,role,m,g,di=None):
 if di is None:di=divergence(v,qs)

 old=anchor(qs,m['commit'])
 return dict(deadlines={},prognosis={},upstream={},future={},origin={},types={},pending=set(),awake=set(),parent={},available={},reach={},goals={},info={},learned={},joint_map={},v=v,role=role,qs=list(qs),ds=[desc(v,q,v,k) for q,k in zip(qs,di)],di=di[:],groups=[(0,*k) for k in di],sign=[signature(v,q,k) for q,k in zip(qs,di)],event=hazard(v),old=old,ref=old,g=g,m=m,M=[],z=np.zeros((len(qs),5)),local={k:np.array(u)*min(1,2/max(1,u[0])) for k,u in m['local'].items()},pairs={},seen=False,steps=0)

def threat(z,t):
 # Pre-action topology, open exits and visible pursuit sector in a local frame.
 f=z['spatial'][t];reach=f[13:21];axis=int(reach.argmax())
 opens=int(sum(reach[::2]>=4));degree=int(sum(reach>0))
 incoming=[]
 if t:
  row=z['spatial'][t-1]
  incoming=[row[k:k+2] for k in (7,10) if row[k+2]]
 rel=-1
 if incoming:
  p=min(incoming,key=lambda u:max(map(abs,u)))
  cosine=float(dirs[axis]@p)/max(.01,float(np.linalg.norm(dirs[axis])*np.linalg.norm(p)))
  rel=1 if cosine>.38 else 2 if cosine<-.38 else 0
 return (int(degree>=5),opens,int(reach[axis]>=4),rel,int(f[21]))
def class_at(z,key):
 if key is None:return -1
 return next((int(t) for t in pressure(z) if threat(z,t)==key),-1)
def extend(s,i,raw):
 one=s['qs'][i];z,allnew=raw;exists=set(s['qs']);new=[q for q in allnew if q not in exists]
 if not new:return []
 pressure_times=pressure(z)
 kind=threat(z,int(pressure_times[-1])) if len(pressure_times) else None
 occurrence=class_at(z,kind)
 ds=batchdesc(s['v'],z,one,new,allnew);u=predict(s['role'],[u for u in s['M'] if not u.get('censored')],np.vstack([s['ds'][i],ds]),0)
 # Top learned responses to the newly observed failure. May also retain the first intervention alone.
 rank=rate(u['prob'][1:,2],256*u['dur'][1:])
 e=s['event'];partial=e and localtime(z,e)<0 and z['n']>e[0]+8 and s['M'][-1]['hit']
 if partial:
  cf=retrieve491.counter(s['v'],new)
  tr,fac,pp,dd,rf=retrieve491.score(s['role'],s['M'][-1],ds,np.c_[geometry(z,new,allnew),cf],u['prob'][1:,2],u['dur'][1:])
  if pricing():
   table=pricing()['rfl' if s['role'] in ('ablate','rfl') else 'ordinary']
   for k,(a,w,h) in enumerate(table[:2]):
    t=tr[:,k].clip(.0001,.9999);tr[:,k]=sig(a+w*np.log(t/(1-t))+h)
  if s['role']=='rfl':
   b=float(u['prob'][0,2])
   pp=b+(1-b)*tr[:,0]-b*tr[:,1]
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
 # Detect a shifted instance of the original class. Operate on real A only.
 upstream=None
 if e and occurrence>e[0] and kind==threat(s['v'],e[0]) and delay.weights() is not None:
  bound=min(e[0],s['M'][-1]['k'])
  opts=[j for j,b in enumerate(new) if 0<=b[9]<8 and 0<=allnew[b][0]<bound]
  if opts:
   def merit(j):
    b=new[j];p=delay.forecast(delay.predictors(z,b,allnew[b][0],occurrence,kind))
    return p[1]-p[2],-rank[j]
   upstream=max(opts,key=merit)
   if upstream not in order:order[-1]=upstream
 for j in order:
  q=new[j];di=allnew[q];s['di'].append(di);s['groups'].append((len(s['M']),*di));s['sign'].append(signature(z,q,di))
 for j in order:
  idx=len(s['qs'])
  if new[j][9]>=0:s['goals'][idx]=z['path'][-1];s['parent'][idx]=i;s['types'][idx]=kind
  if idx in s['parent'] and occurrence>=0 and delay.weights() is not None:
   s['deadlines'][idx]=occurrence
   s['prognosis'][idx]=delay.forecast(delay.predictors(z,new[j],allnew[new[j]][0],occurrence,kind))
   if upstream==j:s['upstream'][idx]=['first',int(bound),int(allnew[new[j]][0])]
  if partial:
   s['joint_map'][idx]=fac[j].tolist();s['info'][idx]=rf[j].tolist()
  if partial:s['learned'][len(s['qs'])]=(float(pp[j]),float(dd[j]),*map(float,tr[j]))
  s['qs'].append(new[j]);s['ds'].append(ds[j].tolist())
  if idx in s['parent'] and remember(s,idx) in s['m']['dormant']:
   # Rebind by public conditional signature, not stale target coordinates. Reinstantiated
   # only if the current real parent trajectory admits this divergent continuation.
   s['pending'].add(idx)
   dt=occurrence
   if 0<=allnew[new[j]][0]<dt:
    s['awake'].add(idx);s['available'][idx]=[1,1]
    if selected_model():s['future'][idx]=timing(future_x(z,new[j],allnew[new[j]][0],dt,kind))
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
 if first>=0 and site is not None:obs['repair_observed']=int(class_at(z,s['types'][i])<0) if s['types'].get(i) is not None else int(site<0)
 later=next((int(t) for t in pressure(z) if t>=first and (target is None or site_dist(z['path'][t],target)>3)),None) if first>=0 else None
 if status.startswith('resolved') and not z['y'][2]:status='resolved_other_danger' if later!=None else 'resolved_caught'
 typ=s['types'].get(i)
 dt=s['deadlines'].get(i,-1);seen=class_at(z,typ)
 delay_code=None;back=None
 if dt>=0:
  delay_code=delay.label(first,dt,seen,z['n'],z['y'][2])
  if delay_code==2 and not z['y'][2]:
   # Only consider earlier alternate exits actually executable on the latest observed prefix.
   ids=[j for j,k in s['parent'].items() if k==s['parent'][i] and 0<=s['qs'][j][9]<8 and not s['z'][j,0]]
   early=[]
   for j,(t,a) in zip(ids,divergence(z,[s['qs'][j] for j in ids]) if ids else []):
    if 0<=t<first:
     p=delay.forecast(delay.predictors(z,s['qs'][j],t,seen,typ))
     early.append((p[1]-p[2],j,t,p))
   if early:
    _,j,t,p=max(early)
    back=[j,first,t,p]
 # Pure diagnostic; only ingest() is permitted to use the proposed route.
 obs['upstream']=back
 return dict(post_code=delay_code,deadline=dt,forecast=s['prognosis'].get(i),back=back,typ=typ,class_at=class_at(z,typ),later=later,first=first,goal=target,at=site,danger=danger,terminal=z['path'][-1],status=status,pred=s['info'].get(i))
def remember(s,i):
 # Conditional statistics never use inactive outcomes. No pooling of default evidence.
 q=s['qs'][i]; tag=s['sign'][i]
 if s['types'].get(i) is not None:
  # Only conditional soft beliefs share a class. No transfer of signed hard evidence.
  return ('public',tag,s['types'][i])
 return ('untyped',tag,tuple(q[4:]),tuple(s['goals'].get(i,())))
def belief(s,i):
 tag=remember(s,i);m=s['m']
 # For an activated AB, the parent counterfactual is estimated BEFORE observing Y.
 r0,m0,g0=s['info'].get(i,[float(s['net']['support'][i]),.5,0.])
 n,k=s['reach'].get(i,(0,0))
 ex,hit=s['available'].get(i,(0,0))
 a,b,total,count=m['conditional'].get(tag,(0,0,0.,0))
 return [(2*r0+k+hit)/(2+n+ex),(2*m0+b)/(2+a),(2*g0+total)/(2+count)]
def update_hyp(s,i,a,visible=True):
 before=belief(s,i)
 stats=s['reach'].setdefault(i,[0,0]);stats[0]+=1;stats[1]+=a['local']
 tag=remember(s,i);m=s['m']
 if not a['local']:
  s['pending'].add(i);s['awake'].discard(i);m['dormant'].add(tag)
 elif visible:
  s['pending'].discard(i);s['awake'].discard(i);m['dormant'].discard(tag)
  u,v,l,k=m['conditional'].get(tag,(0,0,0.,0))
  if 'repair_observed' in a:
   u+=1;v+=a['repair_observed']
  if i in s['parent']:
   j=s['parent'][i];base=s['latest'][j]
   l+=a['summary'][2]-base;k+=1
  m['conditional'][tag]=(u,v,l,k)
 after=belief(s,i)
 if not visible or not a['local']:assert before[1:]==after[1:]
 return [before,after]
def rebind(s,i,z,j,dt):
 # Project the conditional edit onto this observed parent trajectory.
 # No future state/score. New programs get no hard evidence and still have to act.
 if dt<=0 or not selected_model() or j in s['origin']:return
 q=s['qs'][j];kind=s['types'][j];present=set(s['qs'])
 raw=[b for b in expand(s['qs'][i],[(*u,q[9]) for u in dict.fromkeys(z['path'][:dt])]) if b not in present]
 if len(q)>10:raw=[b+q[10:] for b in raw if b+q[10:] not in present]
 if not raw:return
 alts=screen(z,raw,True);pool=[]
 for b,(t,a) in alts.items():
  if not 0<=t<dt:continue
  if signature(z,b,(t,a))[3:]!=s['sign'][j][3:]:continue
  h=timing(future_x(z,b,t,dt,kind));pool.append((h[0]*h[1],-t,b,h))
 if not pool:return
 v,_,b,h=max(pool)
 if j in s['awake'] and v<=np.prod(s['future'][j]):return
 k=len(s['qs']);di=alts[b];s['qs'].append(b)
 s['deadlines'][k]=dt;s['prognosis'][k]=delay.forecast(delay.predictors(z,b,di[0],dt,kind))
 s['origin'][k]=j;s['di'].append(di);s['groups'].append((len(s['M']),*di))
 s['ds'].append(desc(s['v'],b,z,di));s['sign'].append(signature(z,b,di))
 s['types'][k]=kind;s['goals'][k]=z['path'][-1];s['parent'][k]=i;s['future'][k]=h
 s['z']=np.vstack([s['z'],np.zeros((1,5))])
 s['pending'].add(k);s['awake'].add(k);s['available'][k]=[1,1]
 if j in s['info']:s['info'][k]=s['info'][j]
def reopen(s,i,z):
 # Actual recorded rollout of parent A: until first divergence the counterfactual state is identical.
 pool=[j for j in sorted(s['pending']) if s['parent'].get(j)==i]
 if not pool:return []
 events=[]
 for j,(frame,act) in zip(pool,divergence(z,[s['qs'][j] for j in pool])):
  pre=belief(s,j);t=s['available'].setdefault(j,[0,0]);t[0]+=1;t[1]+=frame>=0
  dt=class_at(z,s['types'].get(j))
  early=0<=frame<dt
  post=belief(s,j);events.append([j,frame,act,pre,post,dt,early])
  s['awake'].discard(j)
  if early:
   s['awake'].add(j)
   if selected_model():s['future'][j]=timing(future_x(z,s['qs'][j],frame,dt,s['types'][j]))
 for j,frame,act,pre,post,dt,early in events:rebind(s,i,z,j,dt)
 return events
def reach_state(s,i):
 if s['qs'][i][9]>=0:return belief(s,i)
 return [float(s['net']['support'][i]),float(s['net']['repair'][i]),float(s['net']['delta'][i,2])]
def ingest(s,i,a,raw=()):
 if a is None:return []
 if s['role']=='scalar':a=hide(a);raw=()
 s['M'].append(a);q=s['qs'][i];u,v,y,t=a['summary']
 if q[9]>=0:
  if a.get('upstream') and s['role']!='scalar':
   j,b,t,p=a['upstream'];s['upstream'][j]=['second',b,t];s['prognosis'][j]=p;s['deadlines'][j]=class_at(raw[0],s['types'][j]) if raw else s['deadlines'].get(j,-1)
  a['belief']=update_hyp(s,i,a)
  if not a['local']:
   a['censored']=True
   return []
 s['z'][i]+=[1,y,(1-y)*t,u,v]
 if q[6]<0 or a['hit'] or a['local']:s['local'][loc(q)]=s['local'].get(loc(q),np.zeros(3))+[1,u,v]
 if i==s['old'] and a['hit']:s['seen']=True
 return extend(s,i,raw) if raw and not y else []
@functools.lru_cache(2048)
def conflict(n,w,h,e):
 # Predictive likelihood ratio for the new block under transferred versus fresh
 # Jeffreys evidence. Only discount conflicting priors, never inflate evidence.
 from math import lgamma
 def logp(a,b):return lgamma(a+w)+lgamma(b+n-w)-lgamma(a+b+n)-lgamma(a)-lgamma(b)+lgamma(a+b)
 return np.exp(min(0.,logp(.5+e,.5+h-e)-logp(.5,.5)))
@functools.lru_cache(None)
def pricing():
 return read('rh.json') if (D/'rh.json').exists() else None
def price_heads(s,net):
 if not pricing():return
 tab=pricing()['rfl' if s['role'] in ('ablate','rfl') else 'ordinary']
 def price(x,k,b):
  a,w,h=tab[k];t=np.clip(x,.0001,.9999)
  return sig(a+w*np.log(t/(1-t))+h*b)
 stage=int(sum(not u.get('censored') for u in s['M'])>1)
 ref=s['ref'];last=next(u for u in reversed(s['M']) if not u.get('censored'))
 net['prob'][:,0]=price(net['prob'][:,0],2,last['summary'][0])
 t=net['trans']
 for k in (0,1):t[:,k]=price(t[:,k],k,stage)
 t[ref]=0
 if s['role']=='rfl':
  p=net['prob'][:,2];v=float(p[ref]);p[:]=v+(1-v)*t[:,0]-v*t[:,1]
def estimate(s):
 ref=s['ref'];z=s['z'];m=s['m'];qs=s['qs'];net=predict(s['role'],[u for u in s['M'] if not u.get('censored')],s['ds'],ref);s['net']=net;price_heads(s,net)
 pr=net['prob'][:,2].copy();a=z.copy();s['credit']=np.zeros_like(z)
 if m['context'] is not None:
  h=history([s['M'][0]])[0];sim=np.exp(-4*np.abs(h-m['context']).mean())
 for j,q in enumerate(qs):
  rec=m['tab'].get(s['sign'][j]) if j else None
  if rec is not None:
   vec,feat=rec;similar=np.exp(-5*np.mean(np.abs(feat-s['ds'][j])))
   support=sim*similar*net['support'][j]/max(1,vec[0])
   # Additional trust decay from observed distribution shift. No investigation charge here.
   support*=sim*similar
   if z[j,0]:
    support*=conflict(*z[j,:2],*(vec[:2]/max(1,vec[0])))
   s['credit'][j]=vec*support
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
 for j,(prob,life,up,down) in s['learned'].items():
  pr[j]=prob;duration[j]=life
 # Confirmed contrasts update the appropriate action prior only; never pool default trials.
 frozen=s.get('frozen')
 if frozen and m['book'] and m['cert']==s['sign'][frozen[1]]:
  ep,j,mu,tau=frozen
  tag=(s['sign'][s['old']],s['sign'][j])
  prev=[row for h,row in m['book'] if h==tag and row[0]>ep]
  if prev:
   _,offset=history_info(prev,tau)
   pr[j]+=offset*net['support'][j]
 pr=np.clip(pr,.002,.998);strength=1+net['support']
 count=strength+a[:,0];p=(strength*pr+a[:,1])/count
 dur=np.clip(256*(strength*(1-pr)*duration+a[:,2])/np.maximum(.00001,count*(1-p)),2,256)
 # Re-anchor untried proposals at the incumbent posterior; no future observations.
 if s['role']=='rfl':
  fresh=a[:,0]==0;fresh[ref]=False
  up,down=net['trans'].T
  p[fresh]=(p[ref]+(1-p[ref])*up-p[ref]*down)[fresh]
  for j,(_,_,r,h) in s['learned'].items():
   if fresh[j]:
    b=p[s['parent'][j]];p[j]=b+(1-b)*r-b*h
 # Retain conditional gain. Reach estimates are local to this reset, not carried
 # over as permanent failures. Inactive tests never alter conditional posteriors.
 for i in set(s['reach'])|set(s['available']):
  if i not in s['parent']:
   n,k=s['reach'][i];p[i]=p[0]+(2+k)/(2+n)*(p[i]-p[0]);continue
  j=s['parent'][i];r,m0,g=belief(s,i)
  # Preserve historical conditional measurements in inquiry, not as unconditional deployment credit.
  if 'past_hyp' in s:
   tag=remember(s,i);u0,v0=s['past_hyp'].get(tag,(0.,0))
   if v0:
    _,_,total,hyp_count=s['m']['conditional'].get(tag,(0,0,0.,0))
    g0=s['info'].get(i,[0.,0.,s['net']['delta'][i,2]])[2]
    g=(2*g0+total-u0)/(2+hyp_count-v0)
  if i in s['awake'] and i in s['future']:r=float(np.prod(s['future'][i]))
  p[i]=np.clip(p[j]+r*g,.0001,.9999)
  dur[i]=dur[j]+r*(dur[i]-dur[j])
 return count,p,dur
def choose(s,left):
 cnt,p,dur=estimate(s);g=s['g'];z=s['z'];old=s['old'];remap=s['m']['commit'] is not None and s['qs'][old][6]>=0
 classes=['transfer' if val==0 and ((j==old and remap) or (s['qs'][j][6]>=0 and s['sign'][j] in s['m']['tab'])) else 'once' if val==1 else 'deploy' for j,val in enumerate(z[:,0])]
 if g:
  a,b,c=np.array([g[k] for k in classes]).T;raw=p.clip(.0001,.9999);logits=np.log(raw/(1-raw));adj=sig(a+b*np.minimum(0,logits)+c*np.maximum(0,logits))
 else:adj=p.copy()
 risk=rate(adj,dur)
 blocked=s['pending']-s['awake']
 if blocked:risk[list(blocked)]=2. # outside physical loss rate range
 # A failed alternative is not itself the new incumbent. It cannot displace
 # the protected plan on failed duration alone; other new plans can still win.
 if 'defend' in s:
  stay,failed=s['defend']
  # No negative transfer on duration alone. Another route needs positive
  # paired escape advantage as well as lower expected failure density.
  veto=(adj<=adj[stay])&(risk<=risk[stay]);veto[stay]=False
  risk[veto]=np.nextafter(risk[stay],np.inf)
 test=screen_winner(s,adj,risk,dur)
 best=int(risk.argmin());routing=None
 if routes.weights() is not None or 'train_records' in s:
  best,test,routing=routes.arbitrate(s,adj,risk,dur,left,test)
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
 if blocked:loss[list(blocked)]=1e6
 s['latest']=adj
 return dict(routing=routing,switch=test,risk=risk,raw=p,p=ps,adj=adj,dur=dur,loss=loss,best=best,buy=buy,classes=cls)

def reuse(s,d,visits,i,j):
 m=s['m'];sig=s['sign'];tag=sig[i],sig[j]
 menus=m.get('menus',[])
 match=sum(tag[0] in menu and tag[1] in menu for menu in menus)
 recur=(1+match)/(2+len(menus))
 support=float(s['net']['support'][j])
 drift=float(np.mean(abs(history([s['M'][0]])[0]-m['context']))) if m['context'] is not None else 0.
 uses=sum(recur*support*np.exp(-drift*k) for k in range(1,visits+1))
 # No credit for already deploying j under soft memory. Estimate only the margin
 # against its actual first soft choice on this visit, not against old by default.
 b,risks=s['soft_start']
 margin=max(0.,d['risk'][b]-d['risk'][j]) if j==d['best'] and b!=j else 0.
 paid=m.get('spent',{}).get(tag,0.)/max(1,match)
 saved=uses*(H*margin+paid)
 return float(saved),[visits,recur,support,drift,float(margin),float(paid),int(b)]
def confirm_plan(s,d,left,visits,frozen,logs):
 if not frozen or left<256 or not visits:return
 if any(u['k'] in ('review','verify') for u in logs):return
 nom,j,mu,tau=frozen;i=s['old'];m=s['m']
 if max(d['risk'][i],d['risk'][j])>=2:return
 gross,meta=reuse(s,d,visits,i,j)
 if gross<=0:return
 tag=(s['sign'][i],s['sign'][j]);prev=[b for h,b in m['book'] if h==tag and b[0]>nom]
 if any((u.get('masked') or (u.get('diagnostic') and u['diagnostic']['first']<0)) and u['i'] in (i,j) for u in logs):return
 def ct(k):
  w=[u for u in logs if u['i']==k and u['k'] in ('deploy','probe') and u['left']>=256]
  return len(w),sum(u['y'][2] for u in w)
 n,x=ct(i);l,y=ct(j)
 if n*l and joint_post(prev+[[m['epoch'],mu,[n,x,l,y],[]]],tau)>=.95:return
 ids=(i,j) if n==l else ((j,) if n>l else (i,))
 if left<256*len(ids):return
 risk=d['risk'];p=d['adj'];life=d['dur']
 fee=sum(max(0,risk[k]-risk.min())*(p[k]*256+(1-p[k])*life[k]) for k in ids)
 if gross<=fee:return
 # Posterior predictive success of this minimal confirmation; use both
 # actual paired covariance and independent observations when integrating.
 chances=[]
 pairs=len(ids)==2
 for cell in range(4 if pairs else 2):
  ct0=[n,x,l,y];cc=[]
  if pairs:cc=[int(cell==k) for k in range(4)]
  else:
   k=2*int(ids[0]==j);ct0[k]+=1;ct0[k+1]+=cell
  from evidence491 import step
  a=history_info(prev,tau,True);u,v=step(mu,tau,tuple(ct0),tuple(cc))
  chances.append([float(a@u),float((a@v)/(a@u)),ct0,cc])
 prob=sum(w for w,p0,*_ in chances if p0>=.95)/sum(w for w,*_ in chances)
 val=gross*prob-fee
 if val>0:return ids,float(val),len(ids),[gross,meta,float(fee),chances]
@functools.lru_cache(192)
def observed(c,t,q,cap):
 return roll(c,t,q,cap,receipt=True)
@functools.lru_cache(192)
def proposal(c,t,q,cap):
 return candidates(observed(c,t,q,cap),q)
@functools.lru_cache(12)
def cached_start(c,q):
 v=observed(c,0,q,256);d=candidates(v,q);qs=[q]+list(d)
 return init(v,qs,'rfl',blank(),None,[(-1,-1)]+list(d.values()))
def start(v,q,role,m,cal,c=None):
 if c is not None and role!='fixed' and (not m['commit'] or m['commit'][9]<0):
  base=cached_start(c,q)
  st={k:(v.copy() if isinstance(v,(dict,list,set)) else v) for k,v in base.items()}
  old=anchor(st['qs'],m['commit'])
  st.update(role=role,m=m,g=cal,old=old,ref=old,z=base['z'].copy(),local={k:np.array(u)*min(1,2/max(1,u[0])) for k,u in m['local'].items()})
  return st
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
 if (D/'post.json').exists():model['stack']=read('post.json');model['post']=model['stack']['folds']
 if (D/'quote.json').exists():model['quote']=read('quote.json')
 return model
def targeted(s,d):
 # Candidate whose success would most strongly test a *specific* complementary-rescue prediction.
 # Compare an actual paid test to immediately deploying best. No bonus in subsequent risk.
 options=[j for j in s['joint_map'] if not s['z'][j,0] and j!=d['best'] and d['risk'][j]<2]
 if not options:return None
 def merit(j):
  # Do not rerank the four-factor list by uncalibrated trigger x entropy.
  c=1+s['net']['support'][j];win=(c*d['adj'][j]+1)/(c+1)
  return (s['joint_map'][j][-1]*max(0,d['risk'][d['best']]-float(rate(win,d['dur'][j]))),-d['loss'][j])
 return max(options,key=merit)
def challengers(s,d):
 idx={}
 for j in np.argsort(d['loss']):
  if j!=d['best'] and d['risk'][j]<2:idx.setdefault(int(s['qs'][j][9]>=0),int(j))
 u=targeted(s,d)
 if u is not None:idx[1]=u
 # A recovered candidate competes on conditional expected gain; do not change Top-k.
 resumed=[k for k in s['awake'] if k!=d['best'] and not s['z'][k,0]]
 if resumed:
  def utility(k):
   r,m,g=belief(s,k);return (np.prod(s['future'].get(k,[r]))*g),-d['risk'][k]
  j=max(resumed,key=utility)
  if 1 not in idx or utility(j)>utility(idx[1]):idx[1]=j
 for j in s['upstream']:
  if j!=d['best'] and d['risk'][j]<2 and not s['z'][j,0]:idx['upstream']=j
 return list(dict.fromkeys(idx.values()))
def transition(s,d,j):
 # The joint probabilities must have the same marginals as the action forecast.
 # Preserve estimated discordance while projecting it into the Frechet interval.
 i=s['ref'];r,h=s['net']['trans'][j]
 if j in s['learned']:
  i=s['parent'][j];r,h=s['learned'][j][2:]
 a,b=map(float,d['adj'][[i,j]])
 change=min(max(abs(b-a),(1-a)*r+a*h),a+b,2-a-b) if j!=i else 0.
 return [int(i),a,(change+b-a)/2,(change+a-b)/2]
def history_signals(s,k,p,shift):
 # Soft evidence effective sample size, alignment, applicability loss and contradiction.
 rec=s['m']['tab'].get(s['sign'][k])
 if rec is None:return [0.,0.,0.,0.]
 vec,prior=rec;mass,w=vec[:2];n,y=s['z'][k,:2]
 old=(w+.5)/(mass+1);current=(y+p)/(n+1)
 sim=np.exp(-4*shift-5*np.mean(np.abs(np.subtract(prior,s['ds'][k]))))
 # Posterior overlap in Bernoulli space; uncertainty near 1/2 is not sufficient evidence.
 confidence=mass/(1+mass)*abs(2*old-1)
 incompatible=max(0.,(old-current)*(2*old-1))
 same=sim*confidence*(1-abs(old-current))
 return [same,confidence*sim*incompatible,confidence*(1-sim),sim*(old-current)]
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
 reach,repair,gain=reach_state(s,j)
 known=int(rec is not None);changed=int(not known and any(k[3:]==s['sign'][j][3:] for k in s['m']['tab'] if len(k)>1))
 # Compare an inquiry to this decision's deployed fallback. Never expose the masked historical valuation to 10.
 trace=d.get('routing');bids=trace['bids'] if trace else []
 new=[r for r in bids if r[1]=='revise'];bid=next((k for k in new if k[0]==j),None)
 x.extend([float(bool(new)),max((l[-1] for l in new),default=0.),float(bool(bid)),*(bid[3] if bid else (0.,0.)),float('defend' in s)])
 x.extend([*s['prognosis'].get(j,[0.]*4),int(j in s['upstream'])])
 # Separate realized contradictions (not merely distance from an old descriptor).
 for h in (i,j):
  rec=s['m']['tab'].get(s['sign'][h])
  n,y=s['z'][h,:2]
  if rec is None or n==0:x.extend([0.,0.])
  else:
   v=rec[0];hist=(v[1]+.5)/(1+v[0]);new=(y+.5)/(1+n)
   x.extend([float((hist-.5)*(new-.5)<0)*abs(hist-new),n/(1+n)])
 x.extend(history_signals(s,i,p[i],shift)+history_signals(s,j,p[j],shift))
 x.extend(transition(s,d,j)[2:])
 x.extend([reach,repair,reach*repair*(1-repair)/(3+s['m']['conditional'].get(remember(s,j),(0,0))[0])**2,gain,reach*gain,int(j in s['pending']),int(j in s['awake']),known,changed])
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
def policy(c,role,m,cal,budget=H,visits=0,mode='live',swap=None,snap=None,draw=None,forced=None,offset=0,blind=None,reset=False,keep=None,ask_prior=None,train_records=None,deploy_first=False,observe=None):
 hold=None
 decision=None
 if ask_prior is not None:initial_soft=m['conditional'].copy()
 if not snap:m['epoch']+=1
 epoch=m['epoch']

 if snap:
  s,logs,j,frozen=snap;v=s['v'];m=s['m'];epoch=m['epoch']
 else:
  q=incumbent(c);v=observed(c,0,q,256);s=start(v,q,role,m,cal,c);logs=[];j=0
 if not snap:s['past_hyp']={k:v[2:] for k,v in m['conditional'].items()}
 if train_records is not None:s['train_records']=train_records
 s['visits']=visits;s['sampling']=False;old=s['old'];src=m['commit']
 def take(i,k,t,d=None,z=None):
  q=s['qs'][i];left=budget-s['steps']
  if z is None:z=observed(c,t+offset,q,min(left,256))
  hit=divergence(z,[s['qs'][0]])[0][0] if i else -1
  row=dict(k=k,i=i,t=t,n=z['n'],y=z['y'],rh=hit,left=left,mem=len(s['M']))
  if d:
   net=s['net'];row.update(routing=d['routing'],switch=d['switch'],transition=transition(s,d,i),resumed=i in s['awake'],future=s['future'].get(i),decision=decision,cl=d['classes'][i],raw=float(d['raw'][i]),prob=float(d['p'][i]),best=d['best'],voi=float(d['loss'][d['best']]-d['loss'][i]),ref=s['ref'],delta=net['delta'][i].tolist(),change=net['change'][i].tolist(),inherit=float(s['inherited'][i]),act=float(net['support'][i]),repair=float(net['repair'][i]),pointer=int(net['pointer'][i].argmax()))
  if z['y'] is not None:
   a=encode(v,z,q);a['hit']=int(hit>=0);a['local']=int(q[9]>=0 and divergence(z,[setedit(q,q[4:7])])[0][0]>=0)
   row['diagnostic']=diagnostic(s,i,z,a)
   if t==blind and reset:
    # P pays for exactly the same action as R/F, but preserves the planner state.
    s['M'].append(dict(censored=True,restore=True))
    row.update(fact=digest(s['M'][-1]),new=[],masked=True,restored=True)
   elif t==blind:
    # Identical physical test. Only activation is available to the learner.
    flag=a['local'] if q[9]>=0 else a['hit']
    if q[9]>=0:a['belief']=update_hyp(s,i,a,False)
    else:
     s['reach'][i]=[1,flag]
    s['M'].append(dict(censored=True,reach_only=int(flag)))
    row.update(fact=digest(s['M'][-1]),new=[],masked=True)
   else:
    begin=len(s['qs']);row['reopen']=reopen(s,i,z)
    adapt=s['qs'][begin:];row['rebuilt']=[[k,s['origin'][k],s['future'][k]] for k in range(begin,len(s['qs']))]
    row['new']=adapt+ingest(s,i,a,(z,proposal(c,t+offset,q,min(left,256))) if k!='entry' and not z['y'][2] and role not in ('fixed','scalar') and q[-1]<0 else ());row['fact']=digest(a);row['hyp']=a.get('belief');row['backtrack']=[[k,*v] for k,v in s['upstream'].items()]
  if k=="probe":s["asked"]=True
  logs.append(row);s['steps']+=z['n'];return z
 if not snap:
  take(0,'entry',0,z=v)
  frozen=freeze(s,m) if role!='fixed' and mode not in ('soft','heads') else None;s['frozen']=frozen
 while s['steps']<budget:
  left=budget-s['steps']
  if role=='fixed':j+=1;take(0,'deploy',100+j);continue
  d=choose(s,left);best=d['best'];i=best
  if train_records is not None and left>=256:
   # Cover informative first edits and real second-stage practices, using observed states only.
   if not j and len(s['qs'])>1:
    n0=s['net'];priority=d['adj']+(1-d['adj'])*n0['support']*n0['repair']
    i=1+int(np.argmax(priority[1:]))
   elif j==1 and s['parent']:
    i=next(iter(s['parent']))
  if not j:s['soft_start']=(best,d['risk'])
  if draw is not None and j==draw and left>=256 and len(s['qs'])>1:return (s,logs,j,frozen),d
  if observe is not None and left>=256:observe((s,logs,j,frozen),d)
  j+=1;decision=None
  review=confirm_plan(s,d,left,visits,frozen,logs) if mode not in ('fit','nocert') and forced is None else None
  if forced is None and left>=256 and len(s['qs'])>1 and mode not in ('fit','off','heads') and not any(u['k']=='probe' or u['t']==swap or u['t']==blind for u in logs):
   if mode=='collect':
    opts=challengers(s,d)
    if opts:
     other=random.Random(seed(*c,j,'draw')).choice(opts)
     _,x=candidate(s,d,left,other)
     decision=dict(x=x,candidate=other,value=[0.,0.,1.])
   else:
    # Intervene only on direct historical inputs to inquiry. The incumbent and
    # current physical observations are endogenous to the deployment arm.
    if ask_prior is None:decision=offers(s,d,left,mode)
    else:
     # The counterfactual view changes prior tab/shift, not current within-episode evidence.
     tab=ask_prior['conditional'].copy()
     for key0,stats0 in m['conditional'].items():
      if stats0!=initial_soft.get(key0):
       tab[key0]=tuple(np.array(tab.get(key0,(0,0,0.,0)))+stats0-np.asarray(initial_soft.get(key0,(0,0,0.,0))))
     inquiry=dict(s,m=dict(m,tab=ask_prior['tab'],context=ask_prior['context'],conditional=tab))
     decision=offers(inquiry,d,left,mode)
  ask=decision['value'][2] if decision and mode!='off' else 0.
  if hold is not None:
   # Full receipt already entered history. Resume the pre-test plan once.
   i=hold;hold=None;decision=None;take(i,'deploy',100+j,d)
  elif review and review[1]>max(0,ask):
   ids,val,needed,info=review;decision=None
   if len(ids)==2:
    a=take(old,'review',100+j,d);b=take(ids[1],'review',100+j,d);s['pairs'].setdefault(ids[1],[0]*4)[2*a['y'][2]+b['y'][2]]+=1
   else:take(ids[0],'verify',100+j,d)
   logs[-1].update(confirm_value=val,reserve=needed,info=info,competing=ask);i=ids[-1]
  else:
   ordinary_action=forced is not None and deploy_first
   if forced is not None:i=forced;forced=None
   elif decision:
    other=decision['candidate']
    if ask>0:i=other
    if keep==100+j:i=other
    elif blind==100+j:i=other
    elif swap==100+j:i=best if i==other else other
   if keep==100+j:hold=best
   take(i,'deploy' if ordinary_action or i==best else 'probe',100+j,d)
  if not s['M'][-1].get('censored'):
   if logs[-1]['k']=='probe' and logs[-1]['y'] and not logs[-1]['y'][2]:
    s['ref']=best
    s['defend']=(best,i)
   else:s['ref']=i;s.pop('defend',None)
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
  if blind is None and not any(l.get('diagnostic') and l['diagnostic']['first']<0 and l['i'] in (old,idx) for l in logs) and (cells or min(eligible[::2])):
   tag=(s['sign'][old],s['sign'][idx]);unit=[epoch,mu,eligible,cells]
   m['book'].append((tag,unit))
   strata=[u for h,u in m['book'] if h==tag and u[0]>nom]
   joint=joint_post(strata,tau);test=idx
 def cost(i):
  ll=[l for l in logs if l['k']!='entry' and l['i']==i and l['left']>=256]
  return sum(1-l['y'][2] for l in ll)/max(1,sum(l['n'] for l in ll))
 gross,meta=reuse(s,d,visits,old,held) if test==held else (0.,None)
 fee=sum(l['info'][2] for l in logs if 'confirm_value' in l)
 commit=bool(gross>fee and test==held and joint>=.95 and d['risk'][held]<=d['risk'][old] and cost(held)<=cost(old))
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
 m.setdefault('menus',[]).append(set(s['sign'][:len(qs)-sum(len(l.get('new',[])) for l in logs)]))
 for l in logs:
  if l['k']=='probe':
   tag=(s['sign'][old],s['sign'][l['i']]);sp=m.setdefault('spent',{})
   sp[tag]=sp.get(tag,0.)+max(0,(1-l['y'][2])-l['n']*d['risk'][held])
 m['tab']=tab
 rev=bool(src and qs[old][6]>=0 and qs[held][1:]!=qs[old][1:] and s['seen'] and s['z'][held,0])
 return dict(ask_mask=None if ask_prior is None else 'prior' if ask_prior['context'] is not None else 'empty',increment=[gross,meta,fee],opts=qs,nominations=[k for e,k,_ in m['nom'] if e==epoch],epoch=epoch,frozen=frozen,initial_count=len(s['qs'])-sum(len(l.get('new',[])) for l in logs),signatures=s["sign"],groups=s["groups"],sk=sk,strata=strata,joint=joint,old=old,held=held,src=src,commit=commit,durable=m['commit'],state='Committed' if commit else ('Provisional' if changed else 'Trial/retain'),rev=rev,seen=s['seen'],pairs=s['pairs'],post=post,ct=ct,risks=d['risk'].tolist(),local={str(k):v.tolist() for k,v in s['local'].items()},log=logs,encoded=len(s['M']))
