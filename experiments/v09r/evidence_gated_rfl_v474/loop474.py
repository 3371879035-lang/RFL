"""Unified controller. Kernel identifiers stay in the runner, not the learner."""
from brain474 import *
H=1536
def blank():return dict(commit=None,local={},tab={},context=None)
def key(q):return (q[0],q[3])
def anchor(qs,src):
 if src is not None:
  for i,q in enumerate(qs):
   if key(q)==key(src):return i
 return 0
@functools.lru_cache(None)
def posterior(counts):
 # Cells 00,01,10,11. Same numerical integration grid for every arm.
 arr=np.random.default_rng(474).dirichlet(np.array(counts)+.5,8192);d=arr[:,1]-arr[:,2]
 return [float(np.mean(d>.05)),float(np.mean(abs(d)<=.05)),float(np.mean(d<-.05))]
def calibrated(g,p,k):
 if g is None:return np.asarray(p)
 a,b=g[k];l=np.log(np.clip(p,.0001,.9999)/np.clip(1-np.asarray(p),.0001,.9999));return sig(a+b*l)
def rate(p,d):return (1-p)/np.maximum(1,256*p+(1-p)*d)+(1-p)/256
def init_state(v,qs,role,m,cal):
 e=encode(v);old=anchor(qs,m['commit']);n=len(qs)
 return dict(v=v,e=e,role=role,qs=qs,m=m,old=old,cal=cal,obs=np.zeros((n,5)),net=evaluate(role,v,e,None,qs),local={k:np.array(z)*min(1.,1/max(1,z[0])) for k,z in m['local'].items()},pairs={},seen=False,receipt=None)
def update_net(st,a,allow):
 qs=st['qs'];v=st['v']
 if allow and a and 'seq' in a:
  extra=[q for q in extras(v,a) if q not in qs]
  if extra:qs.extend(extra);st['obs']=np.vstack([st['obs'],np.zeros((len(extra),5))])
 st['receipt']=a;st['net']=evaluate(st['role'],v,st['e'],a,qs)
def beliefs(st):
 n=st['net'];m=st['m'];z=st['obs'];qs=st['qs'];prior=n['prob'][:,2].astype(float)
 if st['role']=='rfl':prior=.65*prior+.20*np.clip(n['prob'][0,2]+n['delta'][:,2],0,1)+.15*n['score']
 else:prior=.85*prior+.15*n['score']
 prior=prior.copy()
 for j,q in enumerate(qs):
  local=st['local'].get(q[0])
  if local is not None and q[1]>=0:
   prior[j]+=.10*(local[1:]-local[0]*n['prob'][j,:2]).mean()/(2+local[0])
 prior=prior.clip(.002,.998);strength=1+n['support'].astype(float)
 a=z.copy()
 for i,q in enumerate(qs):
  rec=m['tab'].get(key(q))
  if rec is not None:
   sim=1/(1+np.mean(np.abs(np.array(st['e']['seq'])-m['context']))*6)
   a[i]+=rec*(.5*sim*n['support'][i]/max(rec[0],1))
 count=strength+a[:,0];wins=strength*prior+a[:,1];fails=count-wins
 dur=np.clip(256*(strength*(1-prior)*n['dur']+a[:,2])/np.maximum(.00001,fails),2,256)
 p=wins/count
 return count,p,dur
def choose(st,left):
 cnt,p,dur=beliefs(st);g=st['cal'];z=st['obs'];old=st['old'];remap=st['m']['commit'] is not None and st['qs'][old][1]>=0
 classes=['transfer' if j==old and remap and val==0 else 'once' if val==1 else 'deploy' for j,val in enumerate(z[:,0])]
 adj=np.array([float(calibrated(g,r,k)) for k,r in zip(classes,p)]);risk=rate(adj,dur);best=int(risk.argmin())
 # A trial is not a durable promotion. Estimate its opportunity cost in remaining real steps.
 losses=[];cls=classes.copy();ps=adj.copy()
 for i in range(len(cnt)):
  if i!=best and classes[i]=='deploy':cls[i]='probe';ps[i]=float(calibrated(g,p[i],'probe'))
  pr=ps[i];dif=min(dur[i]-2,256-dur[i],.55*dur[i]);v=0.;alt=min(risk[k] for k in range(len(cnt)) if k!=i)
  for outcome,length,wt in [(1,256,pr),(0,dur[i]-dif,(1-pr)/2),(0,dur[i]+dif,(1-pr)/2)]:
   f=cnt[i]*(1-pr);d=dur[i] if outcome else (f*dur[i]+length)/(f+1);nxt=rate((cnt[i]*pr+outcome)/(cnt[i]+1),d)
   v+=wt*((1-outcome)*min(left,length)*(1/length+1/256)+max(0,left-length)*min(alt,nxt))
  losses.append(float(v))
 return dict(best=best,buy=int(np.argmin(losses)),risk=risk,loss=losses,raw=p,p=ps,classes=cls,adj=adj,dur=dur)
def observe(st,i,z):
 if i==st['old'] and z['routehit']>=0:st['seen']=True
 if z['y'] is None:return
 a,b,y=z['y'];q=st['qs'][i];st['obs'][i]+=[1,y,(1-y)*z['n']/256,a,b]
 if q[1]<0 or z['localhit']>=0:st['local'][q[0]]=st['local'].get(q[0],np.zeros(3))+[1,a,b]
 if q==TRIAL:update_net(st,encode(z),True)
def policy(c,role,m,cal,budget=H):
 b=base(c);v=roll(c,0,b,receipt=True);qs=common(c,v);st=init_state(v,qs,role,m,cal);old=st['old'];observe(st,0,v);steps=v['n'];logs=[dict(k='entry',i=0,t=0,n=steps,y=v['y'],rh=-1)];j=0;src=m['commit'];tested=set();began=False
 def take(i,k,t,dec):
  nonlocal steps
  left=budget-steps;q=qs[i];o=roll(c,t,q,left,receipt=q==TRIAL)
  logs.append(dict(k=k,i=i,t=t,n=o['n'],y=o['y'],rh=o['routehit'],left=left,cl=dec['classes'][i],raw=float(dec['raw'][i]),prob=float(dec['p'][i]),best=dec['best'],voi=dec['loss'][dec['best']]-dec['loss'][i]))
  observe(st,i,o);steps+=o['n'];return o
 while steps<budget:
  left=budget-steps;d=choose(st,left);i=d['buy'];best=d['best'];j+=1
  # Paired review competes with the expected loss of continuing. Charge BOTH real episodes.
  review=False
  if left>=512 and best!=old:
   counts=st['pairs'].get(best,[0]*4);probs=posterior(tuple(counts));a,h=d['adj'][old],d['adj'][best]
   span=(left+H)*max(0.,d['risk'][old]-d['risk'][best]);unc=1-max(probs)
   cost=sum(1-d['adj'][k] for k in (old,best))-d['risk'][best]*sum(d['adj'][k]*256+(1-d['adj'][k])*d['dur'][k] for k in (old,best))
   review=(span*unc>max(0.,cost) and probs[0]<.95 and h>a)
  if review:
   ap=take(old,'review',100+j,d);bp=take(best,'review',100+j,d)
   st['pairs'].setdefault(best,[0]*4)[2*ap['y'][2]+bp['y'][2]]+=1
  else:take(i,'deploy' if i==best else 'probe',100+j,d)
 d=choose(st,H);risk=d['risk'];mask=st['obs'][:,0]>0;mask[old]=True;held=int(np.where(mask,risk,np.inf).argmin())
 cnts=st['pairs'].get(held,[0]*4);prob=posterior(tuple(cnts));changed=held!=old;commit=bool(changed and prob[0]>=.95 and risk[held]<risk[old])
 if commit:m['commit']=qs[held]
 elif src is None:m['commit']=qs[old]
 # Keep factual evidence distinct from endorsed route. Unconfirmed experiments do not replace the incumbent.
 m['local']=st['local'];m['context']=np.array(st['e']['seq']);m['tab']={key(q):st['obs'][i].copy() for i,q in enumerate(qs) if st['obs'][i,0]}
 rev=bool(src and qs[old][1]>=0 and qs[held][1:]!=qs[old][1:] and st['seen'] and st['obs'][held,0])
 return dict(opts=qs,old=old,held=held,src=src,commit=commit,durable=m['commit'],state='Committed' if commit else ('Provisional' if changed else 'Trial/retain'),rev=rev,seen=st['seen'],pairs=st['pairs'],post=prob,risks=risk.tolist(),local={str(k):v.tolist() for k,v in st['local'].items()},log=logs)

