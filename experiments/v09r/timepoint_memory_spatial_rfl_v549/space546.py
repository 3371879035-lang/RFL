"""Public local program search. Only play() and grading code see native contexts."""
import sys, hashlib
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
legacy=Path(__file__).resolve().parent.parent/'centered_transfer_rfl_v493'
sys.path.insert(0,str(legacy))
import world546 as W
K=8
L=10
BUDGET=1024
DEV=21910000000000000
FORM=22110000000000000
def root(base,group,i,train=False):
 return base+group*10**9+(2*i+1 if train else i)
def play(c,t,q,cap=256):
 v=W.roll(c,t,q,cap,receipt=True)
 return v
def packet(q,v,b):
 # Only logged public observations and actions are replayed by W.divergence
 a=v['spatial']; n=len(a); xy=a[:,:2]; h=a[:,4]%8; d=np.minimum(12,a[:,22])
 u=np.arange(n); stall=(abs(a[:,2:4]-xy).sum(1)==0)
 span=abs(a[:,2:4]-xy[np.maximum(u-6,0)]).max(1)
 slow=1-np.minimum(7,span)/7
 near=1-d/12; closing=(d[np.maximum(0,u-4)]-d)/12
 turn=(np.roll(h,1)!=h);turn[0]=False
 pinch=1-(a[:,13:21]>1).mean(1)
 z=np.stack([stall,slow,near,closing,turn,pinch,a[:,5],a[:,21]],1)
 risk=stall*1.+slow+near+np.maximum(closing,0)+turn*pinch
 proc=np.concatenate([z.mean(0),z[u>=n*.66].mean(0) if n>=3 else z[-1],z[risk.argmax()]])
 return (q,v,b,z,risk,proc)
def condition(row,h):
 head,dx,dy=map(int,row[37:40])
 mask=sum(int(row[13+(head+k)%8]>=3)<<k for k in range(8))
 dot=int(dx*W.dirs[h,0]+dy*W.dirs[h,1])
 d=int(row[22])
 return (256+mask,3*(2 if d<=6 else int(d<=10))+1+(dot>0)-(dot<0),(h-head)%8)
def carry():return True
def rebuild():return True
def plans(q,v,a,risk):
 # Native refuge interprets the public reference point as a place to move away from.
 # Reference hypotheses come from current spawn, conflict, and blocked-side contrast.
 t=int(risk.argmax());r=a[t];spawn=v['path'][0]
 threat=np.array(r[37+1:40],dtype=int)
 exposure=W.dirs@threat
 h=int(np.argmax(r[13:21]-exposure))
 pos=np.array(v['path'][t])
 side=tuple((pos+threat if threat.any() else pos-W.dirs[h]*3).clip(0,63).tolist())
 peak=tuple(pos.tolist())
 bases=list(dict.fromkeys([(2,*spawn,30),(2,*peak,33),(2,*side,32),(2,*spawn,33),(2,*peak,31),(2,*side,30)]))
 keep=[(*b,*q[4:]) for b in bases if b!=q[:4]]
 if q[6]>=0:
  clean=[(*b,*W.EMPTY,*W.EMPTY) for b in [q[:4],*bases]]
  keep=keep[:1]+clean[:1]+keep[1:2]+clean[1:]+keep[2:]
 return list(dict.fromkeys(keep))
def proposals(hist,allow=None):
 q,v,_,z,risk,_=hist[-1];a=v['spatial'];fork=np.flatnonzero(a[:,5])
 pool={}; peaks=[]
 for t in risk.argsort(kind='stable')[::-1].tolist():
  if any(abs(t-i)<9 for i in peaks):continue
  peaks.append(t)
  if len(peaks)==6:break
 for t in peaks:
  nearby=fork[(fork<=t)&(fork>=t-40)]
  for j in nearby[-1:-10:-2].tolist():

   for h in np.flatnonzero(a[j,13:21]>=3).tolist():
    if h==a[j,4]:continue
    patch=condition(a[j],h)
    if patch in (q[4:7],q[7:]):continue
    # Append first; when saturated edit either locus while preserving the other.
    for m in ([4] if q[6]<0 else ([7] if q[9]<0 else [4,7])):
     p=(*q[:m],*patch,*q[m+3:])
     priority=float(risk[t]+a[j,13+h]/14-(t-j)/64)
     if p not in pool or pool[p][0]<priority:pool[p]=(priority,t,j)
 keys=sorted(pool,key=lambda p:-pool[p][0])[:48]
 ans=[q];log=[];seen=set()
 # Retain access to previously deployed plans (including original).
 for p,*_ in reversed(hist[:-1]):
  if p not in ans:ans.append(p)
  if len(ans)==3:break
 allow=rebuild() if allow is None else allow
 alt=plans(q,v,a,risk) if allow else []
 # Round robin between changed bases and local hypotheses, dedup by replay.
 for i in range(max(len(keys),len(alt))):
  if i<len(alt):pool[alt[i]]=(0.,-1,-1)
 order=[p[i] for i in range(max(len(keys),len(alt))) for p in (alt,keys) if i<len(p)]
 for p,(j,h) in zip(order,W.divergence(v,order) if order else []):
  if j<0 or (j,h) in seen or p in ans:continue
  seen.add((j,h));ans.append(p);log.append([*pool[p],j,h])
  if len(ans)==K:break
 return ans,log
def code(q):
 x=[]
 for a,b,h in (q[4:7],q[7:]):
  x.extend([1,*[((a-256)>>i)&1 for i in range(8)],b//3/2,b%3-1,*W.dirs[h]] if h>=0 else [0]*13)
 return x
X=39
S=37
COMPACT=S+24+1+8+8+8
F=COMPACT
def state(h):
 a,v,b=h[-1][:3]
 prior=[(u,t) for q,u,t,*_ in h[:-1] if q==a]
 wins=sum(u['y'][2] for u,t in prior if t<b)
 o,y=next((q,u) for q,u,t,*_ in h if t==b)
 local=o!=a and not v['y'][2] and not y['y'][2] and (v['n']>y['n'] or any(v['y'][k]>y['y'][k] for k in (0,1)))
 return (not prior,int(local),wins, o)
def inputs(hist,Q,arm,block):
 h=hist[-L:]; p0=h[-1][0];m=len(Q)
 fresh,progress,wins,_=state(h)
 x=np.zeros((m,X),'f');tok=np.zeros((m,len(h),F),'f')
 for i,q in enumerate(Q):
  same=[v for p,v,b,*_ in h if p==q]
  x[i]=[*code(q),q==p0,q[4:7]==p0[4:7],q[7:]==p0[7:],len(same)/L,sum(v['y'][2] for v in same)/L,
        sum(p==q and b==block for p,_,b,*_ in h)/L,progress,
        (q[1]-p0[1])/64,(q[2]-p0[2])/64,(q[3]-16)%3/2,q[3]>=31,q[:4]==p0[:4],q[4:]==p0[4:]]
 for j,(p,v,b,z,_,proc) in enumerate(h):
  u=tok[:,j];u[:,:33]=[*code(p),*v['y'],v['n']/256,(block-b)/8,j==len(h)-1,(-1 if fresh else min(2,wins)/2) if j==len(h)-1 else b==block]
  for i,q in enumerate(Q):
   u[i,33:S]=[q==p,q[4:7]==p[4:7],q[7:]==p[7:],(j+1)/len(h)]
  if arm=='d':continue
  a=v['spatial'];u[:,S:S+24]=proc
  for i,(t,act) in enumerate(W.divergence(v,Q)):
   if arm=='m' and x[i,29]==0:
    u[i,S:]=0;continue
   if t<0:continue
   k=act%8
   u[i,S+24:COMPACT]=[1,*z[t],t/256,*W.dirs[k],a[t,13+k]/7,a[t,13+a[t,4]%8]/7,*(a[t,7:9]/10),a[t,9],*z[t:t+16].mean(0)]
 return x,tok
def net(w,x,h):
 def lay(a,k):return a@w[k+'.weight'].T+w[k+'.bias']
 u=np.tanh(lay(x,'q'));t=np.tanh(lay(h,'t'))
 l=(t*u[:,None,:]).sum(2)/8
 a=np.exp(l-l.max(1,keepdims=True));a/=a.sum(1,keepdims=True)
 v=(t*a[:,:,None]).sum(1)
 mid=np.tanh(lay(np.concatenate([u,v,u*v],1),'z'))
 return 1/(1+np.exp(-lay(mid,'o')))
def update(w,x,t,pre):
 p=net(w,x,t)
 if pre is not None:
  p0=net(w,*pre)[:,0]
  summ=t.copy();summ[...,S:]=0
  ps=net(w,x,summ)[:,0]
  base=p0+p[:,13]*(ps-p0)
  post=base+p[:,14]*(p[:,0]-base)
  untried=x[:,29]==0
  p[untried,0]=post[untried]
 return p
def predict(nets,arm,h,Q,b):
 x,t=inputs(h,Q,arm,b)
 pre=inputs(h[:-1],Q,arm,b) if len(h)>1 else None
 return np.mean([update(w,x,t,pre) for w in nets],0)
def delta(p):
 return p[...,8]*p[...,1]*(2*p[...,2]-1)
def valueof(p,arm):
 if p.shape[1]>15:return p[:,15]
 if arm in 'rdmc':
  base=p[0,0]
  v=(1-base)*p[:,6]-base*p[:,12]
  v[0]=0
  return v
 if arm!='s':return delta(p)
 # Average three absolute escape estimates, subtract current estimate only at action time.
 u=p[:,[0,1,8]].mean(1)
 return u-u[0]
def nomination(p,final,arm='r'):
 value=valueof(p,arm)
 if not final:value=.5*(value+p[...,3]-p[...,0:1,0])
 return value[...,1:].argmax(-1)+1
def features(p,j,receipt,final,arm):
 a=p[0];v=p[j];g=valueof(p,arm)[j]
 return np.array([1,g,v[8],v[1],v[2],v[0]-a[0],a[0],v[3]-a[0],*receipt,v[8]*receipt[2],g*receipt[2],float(final),*v[9:13],v[13],v[14]],float)
def revision(p,j,h,final,arm='r'):
 v=h[-1][1];q=h[-1][0];same=[u for a,u,*_ in h[:-1] if a==q]
 strength=sum(u['y'][2] for u in same)/max(1,len(same))
 return np.r_[features(p,j,v['y'],final,arm),v['n']/256,len(same)/L,strength,strength*(1-v['y'][2]),p[j,1]*strength,p[j,1]*v['y'][2]]
def evidence(p,h):
 q,v,b=h[-1][:3]
 past=[u for a,u,t,*_ in h[:-1] if a==q and t<b]
 mean=lambda vals:sum(vals)/max(1,len(vals))
 wins=sum(u['y'][2] for u in past)
 return np.array([1.,wins>0,len(past)/L,wins/L,mean([u['y'][2] for u in past]),mean([u['n']/256 for u in past]),*v['y'],v['n']/256,p[0,7],p[0,0],p[0,3],p[0,7]*(wins>0)])
def reversal(p,h,config):
 ev=evidence(p,h)
 logit=float(ev@config['invalid'])
 return float(1/(1+np.exp(-logit))),bool(ev[1])
def typed(p,j,h,Q,final,arm):
 a,v,b=h[-1][:3];q=Q[j]
 fresh,progress,wins,o=state(h)
 op=0 if q==o else 1 if q[:4]==a[:4] else 2
 prior=[u for t,u,*_ in h if t==q]
 base=revision(p,j,h,final,arm)
 raw=float(valueof(p,arm)[j]) if final else float(.5*(valueof(p,arm)[j]+p[j,3]-p[0,0]))
 stats=np.array([fresh,progress,wins>0,wins>=2,not prior,len(prior)/L,
                  sum(u['y'][2] for u in prior)/L,raw,float(final),v['y'][2],v['n']/256,p[0,7]],float)
 z=np.eye(3)[op]
 x=np.r_[base,stats,z,np.outer(z,stats).ravel(),progress*base]
 group='local' if progress else 'first' if fresh else 'verified' if wins else 'other'
 if arm in 'rdmc':
  x=np.r_[x,p[j,6],p[j,12],(1-p[0,0])*p[j,6],p[0,0]*p[j,12]]
 else:x=np.r_[x,p[j,0],p[j,3],p[j,0]-p[0,0],p[j,3]-p[0,0]]
 return x,raw,op,group+str(int(final))
def scores(p,j,h,Q,final,arm,cfg):
 x,raw,op,key=typed(p,j,h,Q,final,arm)
 vals={'raw':raw}
 win='raw'
 if cfg and 'winner' in cfg:
  vals.update(natural=float(x[:26]@cfg['natural']),typed=float(x@cfg['typed']))
  win=cfg['winner'][key]
 return dict(scores=vals,profit=vals[win],winner=win,op=op,key=key,j=j)
def enhanced(w,arm,h,Q,b,cfg):
 p=predict(w,arm,h,Q,b)
 if cfg and 'rank' in cfg and cfg['rank']['enabled'] and len(Q)>1:
  from exclusive import descriptor,project
  z=descriptor(p,*inputs(h,Q,arm,b))
  score=project(p,z,cfg['rank']['model'])
  return np.c_[p,score]
 return p
def choose(w,arm,h,Q,b,final=False,left=None):
 if isinstance(w,tuple) and 'memory' in w[1] and len(Q)>1 and h[0][2]!=b:
  from use546 import decide
  return decide(w,arm,h,Q,b,final,left)[0]
 return plain(w,arm,h,Q,b,final)
def plain(w,arm,h,Q,b,final=False):
 if not w or len(Q)==1:return Q[0]
 nets,cfg=w if isinstance(w,tuple) else (w,None)
 p=enhanced(nets,arm,h,Q,b,cfg)
 j=int(nomination(p,final,arm))
 if arm in ('r','d','m','c') and not NO_GATE:
  inval,verified=reversal(p,h,cfg) if cfg else (p[0,7],bool(evidence(p,h)[1]))
  if verified and inval<=.5:return Q[0]
 v=scores(p,j,h,Q,final,arm,cfg)['profit'] if cfg else (valueof(p,arm)[j] if final else .5*(valueof(p,arm)[j]+p[j,3]-p[0,0]))
 return Q[j] if v>0 else Q[0]
def trace(h,b):
 q,v,_,z,risk,_=h[-1]
 return [q,v['n'],v['y'],int(risk.argmax()),float(risk.max()),v['trigger']]
def block(c,t,start,hist,b,arm,w,train=None,steps=BUDGET):
 h=list(hist);q=start;left=steps;log=[];example=None
 while left:
  v=play(c,t+len(log),q,left);left-=v['n']
  if v['y'] is None:
   log.append([q,v['n'],None]);break
  h=(h+[packet(q,v,b)])[-L:]
  Q,ex=proposals(h)
  log.append(trace(h,b)+[len(Q),ex])
  if train is not None and len(log)==2:example=(h,Q,b)
  if train is not None and train.random()<.20:q=Q[train.integers(len(Q))]
  else:q=choose(w,arm,h,Q,b,left<256,left)
  if not w and train is not None:q=Q[train.integers(len(Q))]
 assert sum(l[1] for l in log)==steps
 return h,q,log,example

NO_GATE=False
