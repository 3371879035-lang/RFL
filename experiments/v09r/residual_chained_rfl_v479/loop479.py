"""Unified controller. Kernel identifiers stay in the runner, not the learner."""
from brain479 import *
import retrieve479
from net479 import arrays,predict_net
H=1536
def blank():return dict(commit=None,local={},tab={},context=None,book=[],cert=None,nom=[],epoch=0)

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
 arr=np.random.default_rng(479).dirichlet(np.array(counts)+.5,8192);d=arr[:,1]-arr[:,2]
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def calibrated(g,p,k):
 if g is None:return np.asarray(p)
 a,b=g[k];l=np.log(np.clip(p,.0001,.9999)/np.clip(1-np.asarray(p),.0001,.9999));return sig(a+b*l)

@functools.lru_cache(None)
def beta(c):
 n,x,m,y=c;g=np.random.default_rng(479)
 d=g.beta(y+.5,m-y+.5,8192)-g.beta(x+.5,n-x+.5,8192)
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def rate(p,d):return (1-p)/np.maximum(1,256*p+(1-p)*d)
def signature(z,q,di):
 t,a=di
 if t<0:return ('baseline',)
 row=z['spatial'][t];h=int(z['spatial'][t-1,4]%8) if t else 0
 rel=[tuple(z['spatial'][t-1,j:j+2]) for j in (7,10) if t and z['spatial'][t-1,j+2]]
 sector=-1
 if rel:
  p=min(rel,key=lambda p:max(map(abs,p)));sector=((int((dirs@p/np.linalg.norm(dirs,axis=1)).argmax())-h)%8)//2
 return (min(2,int(sum(row[13:21:2]>=4))),sector,int(row[21]),*((k-h)%8 if 0<=k<8 else k for k in key(q)),int(a>=8))
def init(v,qs,role,m,g,di=None):
 if di is None:di=divergence(v,qs)

 old=anchor(qs,m['commit'])
 return dict(v=v,role=role,qs=list(qs),ds=[desc(v,q,v,k) for q,k in zip(qs,di)],di=di[:],groups=[(0,*k) for k in di],sign=[signature(v,q,k) for q,k in zip(qs,di)],event=hazard(v),old=old,ref=old,g=g,m=m,M=[],z=np.zeros((len(qs),5)),local={k:np.array(u)*min(1,2/max(1,u[0])) for k,u in m['local'].items()},pairs={},seen=False,steps=0)

def extend(s,i,raw):
 one=s['qs'][i];z,allnew=raw;new=[q for q in allnew if q not in s['qs']]
 if not new:return []
 ds=batchdesc(s['v'],z,one,new,allnew);u=predict(s['role'],s['M'],np.vstack([s['ds'][i],ds]),0)
 # Top learned responses to the newly observed failure. May also retain the first intervention alone.
 rank=rate(u['prob'][1:,2],256*u['dur'][1:])
 e=s['event'];partial=e and localtime(z,e)<0 and z['n']>e[0]+8 and s['M'][-1]['hit']
 if partial:
  rank=-retrieve479.score(s['role'],s['M'][-1],ds)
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
 for j in order:s['qs'].append(new[j]);s['ds'].append(ds[j].tolist())
 s['z']=np.vstack([s['z'],np.zeros((len(order),5))])
 return [new[j] for j in order]
def ingest(s,i,a,raw=()):
 if a is None:return []
 if s['role']=='scalar':a=hide(a);raw=()
 s['M'].append(a);q=s['qs'][i];u,v,y,t=a['summary'];s['z'][i]+=[1,y,(1-y)*t,u,v]
 if q[6]<0 or a['hit'] or a['local']:s['local'][loc(q)]=s['local'].get(loc(q),np.zeros(3))+[1,u,v]
 if i==s['old'] and a['hit']:s['seen']=True
 return extend(s,i,raw) if raw and not y else []
def estimate(s):
 ref=s['ref'];z=s['z'];m=s['m'];qs=s['qs'];net=predict(s['role'],s['M'],s['ds'],ref);s['net']=net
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
 pr=np.clip(pr,.002,.998);strength=1+net['support']
 count=strength+a[:,0];p=(strength*pr+a[:,1])/count
 dur=np.clip(256*(strength*(1-pr)*net['dur']+a[:,2])/np.maximum(.00001,count*(1-p)),2,256)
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
 # Frozen comparison only. Expected reduction in avoidable per-step failure risk
 # via 2-point posterior predictive integration; no certificate prize.
 if not frozen or left<256 or any(l['k'] in ('review','verify') for l in logs):return None
 i=s['old'];j=frozen[1];p=d['adj'];r=d['risk'];dur=d['dur']
 ct=[sum(l['k'] in ('deploy','probe') and l['i']==k for l in logs) for k in (i,j)]
 options=[(i,j)] if left>=512 else []
 options+=[(k,) for k,z in zip((i,j),ct) if not z]
 best=None;value=0.;base=r.min()
 for ids in options:
  cost=sum((r[k]-base)*(p[k]*256+(1-p[k])*dur[k]) for k in ids)
  span=max(0,left-sum(p[k]*256+(1-p[k])*dur[k] for k in ids))
  reuse=visits*256*s['net']['support'][j] if len(ids)==2 or sum(ct) else 0
  import itertools
  saving=0.
  for yy in itertools.product((0,1),repeat=len(ids)):
   prob=1.;alt=r.copy()
   for k,y in zip(ids,yy):
    prob*=p[k] if y else 1-p[k]
    n=1+s['net']['support'][k]+s['z'][k,0]
    alt[k]=rate((n*p[k]+y)/(n+1),dur[k])
   saving+=prob*(alt[d['best']]-min(alt))
  net=(span+reuse)*saving-cost
  if net>value:best=ids;value=net
 return (best,float(value)) if best else None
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
def gate():return arrays(read('direct.json'))
def challengers(s,d):
 idx={}
 for j in np.argsort(d['loss']):
  if j!=d['best']:idx.setdefault(int(s['qs'][j][9]>=0),int(j))
 return list(idx.values())
def candidate(s,d,left,j):
 i=d['best']
 n=s['net'];q=s['qs'][j];last=s['M'][-1];seq=np.asarray(last['seq']) if last['seq'] is not None else np.zeros((5,18))
 p=d['p'];k=d['dur'];gap=(d['risk'][j]-d['risk'][i])*left;rate0=left*d['risk'][i];val=d['loss'][i]-d['loss'][j]
 x=[left/H,p[i],p[j],k[i]/256,k[j]/256,gap,rate0,val,n['support'][j],n['repair'][j],s['inherited'][j],int(q[-1]>=0),int(q[6]>=28),int(bool(s['event'])),len(s['M'])/8,*last['summary'],seq[:,11].max(),seq[:,12].mean(),seq[:,13].mean(),seq[:,15].mean(),s['z'][j,0],s['z'][i,0],gap*rate0,p[j]*k[j]/256,val*rate0]
 return j,list(map(float,x))
def freeze(s,m):
 # nominate once at block exit. Next encounter: instantiate before any confirmation actions.
 sig=s['sign'];old=s['old'];ds=np.array(s['ds']);cnt=len(ds)
 for epoch,pair,feature in reversed(m['nom']):
  if epoch>=m['epoch'] or pair[0]!=sig[old]:continue
  matches=[k for k in range(cnt) if sig[k]==pair[1]]
  if matches:
   j=min(matches,key=lambda k:np.abs(ds[k]-feature).mean())
   net=predict(s['role'],s['M'],ds,old)
   return [epoch,j,float(net['delta'][j,2]),float(head(s['role'])['tau'])]
 return None
def draws(rng,c,cells):
 if cells:
  a=rng.dirichlet(np.array(cells)+.5,8192);return a[:,1]-a[:,2]
 n,x,m,y=c;return rng.beta(y+.5,m-y+.5,8192)-rng.beta(x+.5,n-x+.5,8192)
def joint_post(strata,tau):
 # Empirical Bayes meta-regression on residuals. Each context contributes its OWN contrast variance.
 rng=np.random.default_rng(479);prec=1/tau**2;rhs=0
 for epoch,mu,ct,cells in strata[:-1]:
  d=draws(rng,ct,cells);w=1/(d.var()+tau*tau);prec+=w;rhs+=w*(d.mean()-mu)
 epoch,mu,ct,cells=strata[-1];d=draws(rng,ct,cells);weight=np.exp(-.5*(d-mu-rhs/prec)**2/(tau*tau+1/prec))
 return float(weight@(d>.05)/weight.sum())
def policy(c,role,m,cal,budget=H,visits=0,mode='live',swap=None,snap=None,draw=None,forced=None,offset=0):
 decision=None
 if not snap:m['epoch']+=1
 epoch=m['epoch']

 if snap:
  s,logs,j,frozen=snap;v=s['v'];m=s['m'];epoch=m['epoch']
 else:
  q=incumbent(c);v=roll(c,0,q,receipt=True);s=start(v,q,role,m,cal);logs=[];j=0
 s['sampling']=mode=='fit';old=s['old'];src=m['commit']
 def take(i,k,t,d=None,z=None):
  q=s['qs'][i];left=budget-s['steps']
  if z is None:z=roll(c,t+offset,q,left,receipt=True)
  hit=divergence(z,[s['qs'][0]])[0][0] if i else -1
  row=dict(k=k,i=i,t=t,n=z['n'],y=z['y'],rh=hit,left=left,mem=len(s['M']))
  if d:
   net=s['net'];row.update(decision=decision,cl=d['classes'][i],raw=float(d['raw'][i]),prob=float(d['p'][i]),best=d['best'],voi=float(d['loss'][d['best']]-d['loss'][i]),ref=s['ref'],delta=net['delta'][i].tolist(),change=net['change'][i].tolist(),inherit=float(s['inherited'][i]),act=float(net['support'][i]),repair=float(net['repair'][i]),pointer=int(net['pointer'][i].argmax()))
  if z['y'] is not None:
   a=encode(v,z,q);a['hit']=int(hit>=0);a['local']=int(q[9]>=0 and divergence(z,[setedit(q,q[4:7])])[0][0]>=0)
   row['new']=ingest(s,i,a,(z,candidates(z,q)) if k!='entry' and not z['y'][2] and role not in ('fixed','scalar') and q[-1]<0 else ());row['fact']=digest(a)
  logs.append(row);s['steps']+=z['n'];return z
 if not snap:
  take(0,'entry',0,z=v)
  frozen=freeze(s,m) if role!='fixed' else None
 while s['steps']<budget:
  left=budget-s['steps']
  if role=='fixed':j+=1;take(0,'deploy',100+j);continue
  d=choose(s,left);best=d['best'];i=best
  if draw is not None and j==draw and left>=256 and len(s['qs'])>1:return (s,logs,j,frozen),d
  j+=1;decision=None
  review=confirm_plan(s,d,left,visits,frozen,logs) if mode not in ('fit','nocert') and forced is None else None
  if review:
   ids,val=review;decision=None
   if len(ids)==2:
    a=take(old,'review',100+j,d);b=take(ids[1],'review',100+j,d);s['pairs'].setdefault(ids[1],[0]*4)[2*a['y'][2]+b['y'][2]]+=1
   else:take(ids[0],'verify',100+j,d)
   logs[-1]['confirm_value']=val;i=ids[-1]
  else:
   if forced is not None:i=forced;forced=None
   elif left>=256 and len(s['qs'])>1 and mode!='fit':
    picks=[]
    for other in challengers(s,d):
     if mode=='single' and s['qs'][other][9]>=0:continue
     _,x=candidate(s,d,left,other);value=predict_net(gate(),x)
     picks.append(dict(x=x,candidate=other,value=value))
    if picks:
     decision=max(picks,key=lambda k:k['value'][2]);other=decision['candidate']
     if decision['value'][2]>0 and mode!='off':i=other
     if swap==100+j:i=best if i==other else other
   take(i,'deploy' if i==best else 'probe',100+j,d)
  s['ref']=i
 if role=='fixed':return dict(opts=s['qs'],held=0,log=logs,encoded=len(s['M']))
 d=choose(s,H);mask=s['z'][:,0]>0;mask[old]=True;held=int(np.argmin(np.where(mask,d['risk'],np.inf)))
 # Comparable stratum = this reset scene only, private iid tapes, predictable assignments.
 # Old and candidate must be physically exercised; paired tapes never enter Beta.
 def tally(i):
  rows=[l for l in logs if l['i']==i and l['y'] and l['k']!='review' and l['left']>=256]
  return len(rows),sum(l['y'][2] for l in rows)
 ct=(*tally(old),*tally(held));paired=s['pairs'].get(held)
 post=posterior(tuple(paired)) if paired else beta(ct)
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
  if cells or min(eligible[::2]):
   tag=(s['sign'][old],s['sign'][idx]);unit=[epoch,mu,eligible,cells]
   m['book'].append((tag,unit))
   strata=[u for h,u in m['book'] if h==tag and u[0]>nom]
   joint=joint_post(strata,tau);test=idx
 def cost(i):
  ll=[l for l in logs if l['k']!='entry' and l['i']==i and l['left']>=256]
  return sum(1-l['y'][2] for l in ll)/max(1,sum(l['n'] for l in ll))
 commit=bool(test==held and joint>=.95 and d['risk'][held]<=d['risk'][old] and cost(held)<=cost(old))
 if changed and sk[0]!=sk[1] and not any(k==sk for _,k,_ in m['nom']):m['nom'].append((epoch,sk,s['ds'][held]))
 if commit:
  m['commit']=qs[held];m['cert']=sk[1] if held else None
 elif src is None:m['commit']=qs[old]
 m['local']=s['local'];m['context']=history([s['M'][0]])[0]
 tab={k:(v*.5,h) for k,(v,h) in m['tab'].items()}
 for i,q in enumerate(qs):
  if i and s['z'][i,0]:
   vec,h=tab.get(s['sign'][i],(np.zeros(5),None));tab[s['sign'][i]]=(vec+s['z'][i],np.array(s['ds'][i]))
 m['tab']=tab
 rev=bool(src and qs[old][6]>=0 and qs[held][1:]!=qs[old][1:] and s['seen'] and s['z'][held,0])
 return dict(opts=qs,epoch=epoch,frozen=frozen,initial_count=len(s['qs'])-sum(len(l.get('new',[])) for l in logs),signatures=s["sign"],groups=s["groups"],sk=sk,strata=strata,joint=joint,old=old,held=held,src=src,commit=commit,durable=m['commit'],state='Committed' if commit else ('Provisional' if changed else 'Trial/retain'),rev=rev,seen=s['seen'],pairs=s['pairs'],post=post,ct=ct,risks=d['risk'].tolist(),local={str(k):v.tolist() for k,v in s['local'].items()},log=logs,encoded=len(s['M']))
