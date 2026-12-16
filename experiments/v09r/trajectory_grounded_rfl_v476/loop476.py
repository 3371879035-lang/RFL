"""Unified controller. Kernel identifiers stay in the runner, not the learner."""
from brain476 import *
H=1536
def blank():return dict(commit=None,local={},tab={},context=None)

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
 arr=np.random.default_rng(476).dirichlet(np.array(counts)+.5,8192);d=arr[:,1]-arr[:,2]
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def calibrated(g,p,k):
 if g is None:return np.asarray(p)
 a,b=g[k];l=np.log(np.clip(p,.0001,.9999)/np.clip(1-np.asarray(p),.0001,.9999));return sig(a+b*l)

@functools.lru_cache(None)
def beta(c):
 n,x,m,y=c;g=np.random.default_rng(476)
 d=g.beta(y+.5,m-y+.5,8192)-g.beta(x+.5,n-x+.5,8192)
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def rate(p,d):return (1-p)/np.maximum(1,256*p+(1-p)*d)
def init(v,qs,role,m,g):
 old=anchor(qs,m['commit'])
 return dict(v=v,role=role,qs=list(qs),ds=[descriptor(v,q) for q in qs],old=old,ref=old,g=g,m=m,M=[],z=np.zeros((len(qs),5)),local={k:np.array(u)*min(1,2/max(1,u[0])) for k,u in m['local'].items()},pairs={},seen=False,steps=0)

def extend(s,i,raw):
 one=s['qs'][i];new=[q for q in expand(one,raw) if q not in s['qs']]
 if not new:return []
 ds=[descriptor(s['v'],q) for q in new];u=predict(s['role'],s['M'],[s['ds'][i]]+ds,0)
 # Top learned responses to the newly observed failure. May also retain the first intervention alone.
 rank=rate(u['prob'][1:,2],256*u['dur'][1:])
 order=np.argsort(rank)[:3]
 for j in order:s['qs'].append(new[j]);s['ds'].append(ds[j])
 s['z']=np.vstack([s['z'],np.zeros((len(order),5))])
 return [new[j] for j in order]
def ingest(s,i,a,raw=()):
 if a is None:return []
 if s['role']=='scalar':a=hide(a);raw=()
 s['M'].append(a);q=s['qs'][i];u,v,y,t=a['summary'];s['z'][i]+=[1,y,(1-y)*t,u,v]
 if q[6]<0 or a['hit'] or a['local']:s['local'][loc(q)]=s['local'].get(loc(q),np.zeros(3))+[1,u,v]
 if i==s['old'] and (a['hit'] or a['local']):s['seen']=True
 return extend(s,i,raw) if raw and not y else []
def estimate(s):
 ref=s['ref'];z=s['z'];m=s['m'];qs=s['qs'];net=predict(s['role'],s['M'],s['ds'],ref);s['net']=net
 pr=net['prob'][:,2].copy();a=z.copy()
 if m['context'] is not None:
  h=history([s['M'][0]])[0];sim=np.exp(-4*np.abs(h-m['context']).mean())
 for j,q in enumerate(qs):
  rec=m['tab'].get(key(q))
  if rec is not None:
   vec,feat=rec;similar=np.exp(-5*np.mean(np.abs(feat-s['ds'][j])))
   a[j]+=vec*(sim*similar*net['support'][j]/max(1,vec[0]))
  evidence=s['local'].get(loc(q))
  if evidence is not None and q[6]>=0:pr[j]+=.1*(evidence[1:]-evidence[0]*net['prob'][j,:2]).mean()/(2+evidence[0])
 pr=np.clip(pr,.002,.998);strength=1+net['support']
 count=strength+a[:,0];p=(strength*pr+a[:,1])/count
 dur=np.clip(256*(strength*(1-pr)*net['dur']+a[:,2])/np.maximum(.00001,count*(1-p)),2,256)
 return count,p,dur
def choose(s,left):
 cnt,p,dur=estimate(s);g=s['g'];z=s['z'];old=s['old'];remap=s['m']['commit'] is not None and s['qs'][old][6]>=0
 classes=['transfer' if val==0 and ((j==old and remap) or (s['qs'][j][6]>=0 and key(s['qs'][j]) in s['m']['tab'])) else 'once' if val==1 else 'deploy' for j,val in enumerate(z[:,0])]
 adj=np.array([float(calibrated(g,r,k)) for k,r in zip(classes,p)]);risk=rate(adj,dur);best=int(risk.argmin())
 cls=classes.copy();ps=adj.copy()
 for i in range(len(cnt)):
  if i!=best and cls[i]=='deploy':cls[i]='probe';ps[i]=float(calibrated(g,p[i],'probe'))
 # One-action lookahead. No term for obtaining a certificate.
 diff=np.minimum.reduce([dur-2,256-dur,.55*dur]);f=cnt*(1-ps);alt=np.where(np.arange(len(p))==best,np.partition(risk,1)[1],risk[best]);loss=np.zeros(len(p))
 for y,L,w in [(1,256,ps),(0,dur-diff,(1-ps)/2),(0,dur+diff,(1-ps)/2)]:
  d=dur if y else (f*dur+L)/(f+1);nxt=rate((cnt*ps+y)/(cnt+1),d)
  loss+=w*((1-y)*(left>=L)+np.maximum(0,left-L)*np.minimum(nxt,alt))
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
 qs=menu(v,q)
 src=m['commit']
 if src and src[9]>=0:
  one=anchor(qs,setedit(q,src[4:7]));compatible=[u for u in expand(qs[one],atoms(v)) if key(u)==key(src)]
  if compatible:qs.append(min(compatible,key=lambda u:site_dist(u[7:9],src[7:9])))
 if role=='fixed':qs=[q]
 return init(v,qs,'ordinary' if role=='fixed' else role,m,cal)
def policy(c,role,m,cal,budget=H,visits=0):
 q=incumbent(c);v=roll(c,0,q,receipt=True);s=start(v,q,role,m,cal);old=s['old'];src=m['commit'];logs=[];j=0
 def take(i,k,t,d=None,z=None):
  q=s['qs'][i];left=budget-s['steps']
  if z is None:z=roll(c,t,q,left,receipt=True)
  row=dict(k=k,i=i,t=t,n=z['n'],y=z['y'],rh=max(z['trigger']),left=left,mem=len(s['M']))
  if d:
   net=s['net'];row.update(cl=d['classes'][i],raw=float(d['raw'][i]),prob=float(d['p'][i]),best=d['best'],voi=float(d['loss'][d['best']]-d['loss'][i]),ref=s['ref'],delta=net['delta'][i].tolist(),change=net['change'][i].tolist(),pointer=int(net['pointer'][i].argmax()))
  if z['y'] is not None:
   a=encode(v,z,q);row['new']=ingest(s,i,a,atoms(z) if k!='entry' and not z['y'][2] and role!='fixed' else ());row['fact']=digest(a)
  logs.append(row);s['steps']+=z['n'];return z
 take(0,'entry',0,z=v)
 while s['steps']<budget:
  left=budget-s['steps']
  if role=='fixed':j+=1;take(0,'deploy',100+j);continue
  d=choose(s,left);i=d['buy'];best=d['best'];j+=1
  if confirm_plan(s,d,left,visits):
   a=take(old,'review',100+j,d);b=take(best,'review',100+j,d);s['pairs'].setdefault(best,[0]*4)[2*a['y'][2]+b['y'][2]]+=1
  else:take(i,'deploy' if i==best else 'probe',100+j,d)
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
 commit=bool(changed and (paired or min(ct[0],ct[2])>=2) and post[0]>=.95 and d['risk'][held]<=d['risk'][old] and actual(held)<=actual(old))
 if commit:m['commit']=qs[held]
 elif src is None:m['commit']=qs[old]
 m['local']=s['local'];m['context']=history([s['M'][0]])[0]
 tab={k:(v*.5,h) for k,(v,h) in m['tab'].items()}
 for i,q in enumerate(qs):
  if s['z'][i,0]:
   vec,h=tab.get(key(q),(np.zeros(5),None));tab[key(q)]=(vec+s['z'][i],np.array(s['ds'][i]))
 m['tab']=tab
 rev=bool(src and qs[old][6]>=0 and qs[held][1:]!=qs[old][1:] and s['seen'] and s['z'][held,0])
 return dict(opts=qs,old=old,held=held,src=src,commit=commit,durable=m['commit'],state='Committed' if commit else ('Provisional' if changed else 'Trial/retain'),rev=rev,seen=s['seen'],pairs=s['pairs'],post=post,ct=ct,risks=d['risk'].tolist(),local={str(k):v.tolist() for k,v in s['local'].items()},log=logs,encoded=len(s['M']))
