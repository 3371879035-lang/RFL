"""Unified controller. Kernel identifiers stay in the runner, not the learner."""
from brain478 import *
from net478 import arrays,predict_net
H=1536
def blank():return dict(commit=None,local={},tab={},context=None,book=[],cert=None,nom=[],epoch=0)

def key(q):
 # transfer operation family, not absolute coordinates
 return (q[6],q[9])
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
 arr=np.random.default_rng(478).dirichlet(np.array(counts)+.5,8192);d=arr[:,1]-arr[:,2]
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def calibrated(g,p,k):
 if g is None:return np.asarray(p)
 a,b=g[k];l=np.log(np.clip(p,.0001,.9999)/np.clip(1-np.asarray(p),.0001,.9999));return sig(a+b*l)

@functools.lru_cache(None)
def beta(c):
 n,x,m,y=c;g=np.random.default_rng(478)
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
 # keep diverse genuine moves; global shortlist plus best per early outlet, local and switch
 if s['role']=='rfl':rank*=np.exp(-.45*u['inter'][1:]-.5*u['joint'][1:])
 order=[];used=set();groups=set()
 for k in np.argsort(rank):
  h=new[k][-1];b=(0 if h<8 else 1 if h<28 else 2 if h<40 else 3,allnew[new[k]][0]//64)
  if b not in used:order.append(k);used.add(b);groups.add(allnew[new[k]])
  if len(order)==7:break
 for k in np.argsort(rank):
  if len(order)>=9:break
  if allnew[new[k]] not in groups:order.append(k);groups.add(allnew[new[k]])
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
  if evidence is not None and q[6]>=0:pr[j]+=.1*(evidence[1:]-evidence[0]*net['prob'][j,:2]).mean()/(2+evidence[0])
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
  if m['cert']==s['sign'][j]:pr[j]+=.025*(1-pr[j])
 s['inherited']=inherited
 if s['role']=='rfl':
  # shrink uncertain edits toward the current reference, not toward zero
  act=net['support'];pr=pr+.35*(1-act)*(pr[ref]-pr);pr[0]=net['prob'][0,2]
  pr+=.04*np.array([q[9]>=0 for q in qs])*net['inter']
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
 if s['event'] and s['role']=='rfl':learn*=.5+.5*s['net']['repair']
 learn[best]=1
 loss+=np.maximum(plain-loss,0)*(1-learn)
 buy=int(loss.argmin()) if left>=256 else best
 return dict(risk=risk,raw=p,p=ps,adj=adj,dur=dur,loss=loss,best=best,buy=buy,classes=cls)

def confirm_plan(s,d,left,visits):
 # Pay only one pair at a time. Expected savings limited to reacquiring on future visits.
 i=s['old'];j=d['best'];p=d['adj'];r=d['risk']
 if i==j or not visits or left<512 or p[j]<=p[i] or not min(s['z'][i,0],s['z'][j,0]):return False
 ct=s['pairs'].get(j,[0]*4);before=posterior(tuple(ct))[0]
 if before>=.95:return False
 after=posterior((ct[0],ct[1]+1,ct[2],ct[3]))[0]
 one=(r[i]-r[j])*(p[i]*256+(1-p[i])*d['dur'][i])
 return one>0 and visits*one*s['net']['support'][j]*(1-p[i])*p[j]*(after-before)>one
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
def gate():return arrays(read('gated.json' if os.environ.get('V478_PILOT')=='yes' else 'direct.json'))
def candidate(s,d,left):
 i=d['best'];j=int(np.argmin(np.where(np.arange(len(s['qs']))==i,np.inf,d['loss'])))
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
 rng=np.random.default_rng(478);prec=1/tau**2;rhs=0
 for epoch,mu,ct,cells in strata[:-1]:
  d=draws(rng,ct,cells);w=1/(d.var()+tau*tau);prec+=w;rhs+=w*(d.mean()-mu)
 epoch,mu,ct,cells=strata[-1];d=draws(rng,ct,cells);weight=np.exp(-.5*(d-mu-rhs/prec)**2/(tau*tau+1/prec))
 return float(weight@(d>.05)/weight.sum())
def policy(c,role,m,cal,budget=H,visits=0,mode='live',swap=None):
 m['epoch']+=1;epoch=m['epoch'];decision=None

 q=incumbent(c);v=roll(c,0,q,receipt=True);s=start(v,q,role,m,cal);old=s['old'];src=m['commit'];logs=[];j=0
 def take(i,k,t,d=None,z=None):
  q=s['qs'][i];left=budget-s['steps']
  if z is None:z=roll(c,t,q,left,receipt=True)
  hit=divergence(z,[s['qs'][0]])[0][0] if i else -1
  row=dict(k=k,i=i,t=t,n=z['n'],y=z['y'],rh=hit,left=left,mem=len(s['M']))
  if d:
   net=s['net'];row.update(decision=decision,cl=d['classes'][i],raw=float(d['raw'][i]),prob=float(d['p'][i]),best=d['best'],voi=float(d['loss'][d['best']]-d['loss'][i]),ref=s['ref'],delta=net['delta'][i].tolist(),change=net['change'][i].tolist(),inherit=float(s['inherited'][i]),act=float(net['support'][i]),repair=float(net['repair'][i]),pointer=int(net['pointer'][i].argmax()))
  if z['y'] is not None:
   a=encode(v,z,q);a['hit']=int(hit>=0);a['local']=int(q[9]>=0 and divergence(z,[setedit(q,q[4:7])])[0][0]>=0)
   row['new']=ingest(s,i,a,(z,candidates(z,q)) if k!='entry' and not z['y'][2] and role not in ('fixed','scalar') and q[-1]<0 else ());row['fact']=digest(a)
  logs.append(row);s['steps']+=z['n'];return z
 take(0,'entry',0,z=v)
 frozen=freeze(s,m) if role!='fixed' else None
 while s['steps']<budget:
  left=budget-s['steps']
  if role=='fixed':j+=1;take(0,'deploy',100+j);continue
  d=choose(s,left);i=d['buy'];best=d['best'];j+=1
  decision=None
  if confirm_plan(s,d,left,visits):
   a=take(old,'review',100+j,d);b=take(best,'review',100+j,d);s['pairs'].setdefault(best,[0]*4)[2*a['y'][2]+b['y'][2]]+=1
  else:
   if left>=256 and len(s['qs'])>1:
    other,x=candidate(s,d,left)
    value=predict_net(gate(),x) if mode!='fit' else [x[7],0.,x[7]]
    i=other if value[2]>0 else best
    if mode=='off' or (mode=='single' and s['qs'][i][-1]>=0):i=best
    if swap==100+j:i=best if i==other else other
    decision=dict(x=x,candidate=other,value=value)
   take(i,'deploy' if i==best else 'probe',100+j,d)
  s['ref']=i if not s['pairs'] else best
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
   v=[l for l in logs if l['k'] in ('deploy','probe') and l['left']>=256 and l['i']==k]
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
