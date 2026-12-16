from brain472 import *
H=1536
def blank():return dict(held=None,local={},routes={})
def token(q):return (q[0],q[3])
def run(c,role,mem):
 v=prefix(c);options=menu(v,inc(c)[0]);x=[action(v,q) for q in options];pre=public(v);base=inc(c);src=mem['held'];old=base
 if src:
  candidates=[q for q in options if token(q)==token(src)]
  old=candidates[0] if candidates else next((q for q in options if q[0]==src[0] and q[1]<0),base)
 steps=v['n'];log=[dict(k='entry',n=steps,y=v['y'],q=base)];f=None
 # New encounter: a remapped program receives at most half an equivalent observation.
 pri=predict(role,pre,x);obs=np.zeros((len(x),5));offset=np.zeros_like(obs)
 def vec(y,n):return np.array([1,y[2],(1-y[2])*n/256,y[0],y[1]],float)
 for i,q in enumerate(options):
  z=mem['routes'].get(token(q))
  if z is not None:offset[i]=z*(.5/max(z[0],.5))
 local={k:np.asarray(a)*min(1,1/max(a[0],1)) for k,a in mem['local'].items()}
 def update(i,z):
  nonlocal f,pri
  obs[i]+=vec(z['y'],z['n'])
  if z['localhit']>=0 or options[i][1]<0:
   k=options[i][0];local[k]=local.get(k,np.zeros(3))+np.array([1,*z['y'][:2]])
  if options[i]==(2,*W.EMPTY):
   f=receipt(z);pri=predict(role,pre,x,f)
 def posterior():
  a=offset+obs;cnt=2+a[:,0];pp=pri[:,2].copy()
  for i,q in enumerate(options):
   le=local.get(q[0]);
   if le is not None and q[1]>=0:pp[i]=np.clip(pp[i]+float((le[1:]-le[0]*pri[i,:2])@coef())/(5+le[0]),.005,.995)
  s=2*pp+a[:,1];pf=cnt-s;dur=np.maximum(2,256*(2*(1-pp)*pri[:,3]+a[:,2])/pf)
  return cnt,s,pf,np.clip(dur,2,256)
 def rate(cnt,s,pf,dur):
  # Physical renewals plus missed escape opportunities; time alive never earns a success or positive return.
  return pf/np.maximum(1,256*s+pf*dur)+(pf/cnt)/256
 if v['y'] is not None:obs[options.index(base)]+=vec(v['y'],v['n'])
 held=options.index(old);rev=False;seen=False;changes=0;j=0
 while steps<H:
  left=H-steps;cnt,s,pf,dur=posterior();rates=rate(cnt,s,pf,dur);best=int(rates.argmin());costs=[];prob=s/cnt
  # One observation now then exploit best updated posterior; SAME calculation for incumbent and challengers.
  for i in range(len(x)):
   alt=np.min(np.delete(rates,i));loss=0.
   for ok,n,weight in ((1,256,prob[i]),(0,dur[i]-min(dur[i]-2,256-dur[i],dur[i]*.55),(1-prob[i])*.5),(0,dur[i]+min(dur[i]-2,256-dur[i],dur[i]*.55),(1-prob[i])*.5)):
    newdur=dur[i] if ok else (pf[i]*dur[i]+n)/(pf[i]+1)
    marginal=rate(cnt[i]+1,s[i]+ok,pf[i]+1-ok,newdur)
    spend=min(n,left);loss+=weight*((1-ok)*spend/n+spend*(1-ok)/256+max(0,left-n)*min(alt,marginal))
   costs.append(loss)
  i=int(np.argmin(costs));q=options[i];kind='deploy' if i==best else 'probe';z=roll(c,100+j,q,min(left,256),q==(2,*W.EMPTY));j+=1;steps+=z['n']
  changes+=int(best!=held);held=best
  if q==old and z['routehit']>=0:seen=True
  log.append(dict(k=kind,q=q,h=options[held],n=z['n'],y=z['y'],rh=z['routehit'],lh=z['localhit'],p=float(prob[i]),loss=costs[i],remaining=left))
  if z['y'] is not None:update(i,z)
 cnt,s,pf,dur=posterior();eligible=(obs[:,0]>0);eligible[options.index(old)]=True;held=int(np.where(eligible,rate(cnt,s,pf,dur),np.inf).argmin());end=options[held];rev=bool(src and src[1]>=0 and old[1]>=0 and end[1:]!=old[1:] and seen and obs[held,0]>0)
 mem['local']=local;mem['held']=end
 for i,q in enumerate(options):
  if obs[i,0]:mem['routes'][token(q)]=offset[i]+obs[i]
 return dict(opts=options,src=src,old=old,held=end,rev=rev,local_kept=rev and end[0]==old[0],log=log,changes=changes,route_counts=obs.tolist(),local={str(k):a.tolist() for k,a in local.items()})
def transfers(r):
 import copy
 out=[]
 for role in ('rfl','ordinary'):
  m=blank();src=run(ctx(r),role,m);branches=[]
  for ch in (0,1):branches.append(run(ctx(r,1,ch),role,copy.deepcopy(m)))
  out.append(dict(src=src,br=branches))
 return dict(r=r,arms=out)
def stream(r):
 out=[]
 for role in ('rfl','ordinary'):
  m=blank();out.append([run(ctx(r,j,int(j>=4)),role,m) for j in range(8)])
 return dict(r=r,arms=out)

