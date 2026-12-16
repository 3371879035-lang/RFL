"""Only one route and one actual controller per application-time are exposed to this learner."""
from fit444 import *
def zero():return dict(k='mean',b=0.)
def bankfit(X,y,w):
 if not len(y):return zero()
 X=np.stack(X);y=np.asarray(y);w=np.asarray(w);w=w/w.sum();mx=w@X;sd=np.sqrt(w@(X-mx)**2);sd[sd<1e-8]=1.;D=(X-mx)/sd;mu=w@y;cf=np.linalg.solve(D.T@(w[:,None]*D)+.3*np.eye(len(mx)),D.T@(w*(y-mu)));return dict(k='ridge',b=mu,xm=mx.tolist(),sd=sd.tolist(),coef=cf.tolist())
def score(m,x):return float(predict_head(m,x,0.))
def swap(rts,levels,values):
 out=values.copy();moved=0
 for a in (0,1,2):
  ks=np.flatnonzero(levels==a)
  if len(ks)<2:continue
  ix=ks[np.argsort(rts[ks],kind='stable')];uq,ns=np.unique(rts[ix],return_counts=True);shift=max(ns)
  if 2*shift>len(ix):continue
  src=np.roll(ix,shift);assert (rts[ix]!=rts[src]).all();out[ix]=values[src];moved+=len(ix)
 return out,moved
def blank():return [[],[],[]]
class Practice:
 def __init__(self,d):self.d=d
 def before(self,i,b,t):return self.d['X'][i,b,t,0],bool(self.d['valid'][i,b,t])
 def scout(self,i,b,t):return np.r_[self.d['Z'][i,b,t,0],self.d['lc'][i,b,t]/B],int(self.d['s'][i,b,t])
 def settle(self,i,b,t,route,tapes,times):
  d=self.d;r=d['levels'][i,b,t,0,route-1] if route else d['O'][i,b,t];used=np.where(times<r[1],d['inc'][i],r[0]);seen=d['y'][i,b,tapes,used];return r.tolist(),used.tolist(),seen.tolist()
def main():
 out=N/'factual';out.mkdir();d=loadnew('practice',('rt','X','Z','valid','lc','s','inc','levels','O','y'));p=Practice(d);rt=d['rt'];ur,iv,nc=np.unique(rt,return_inverse=True,return_counts=True);fold=np.array([hh('batch444:'+str(r))%8 for r in rt]);rng=np.random.default_rng(44476823);mem=[[blank(),blank()] for m in range(2)];models=[[zero(),zero()] for k in range(2)];history=[];stats=[];oldmean=0.;sy=0.;nn=0;path=out/'chosen.jsonl.gz'
 with gzip.open(path,'xt',encoding='utf8',compresslevel=1) as ff:
  for f in range(8):
   records=[];traj=Counter();ut=0;coef_before=hashlib.sha256(enc(models[0]).encode()).hexdigest()
   for i in np.flatnonzero(fold==f):
    for b in range(2):
     for rep in range(2):
      x,valid=p.before(i,b,rep);s0=score(models[0][0],x);g0=s0>0;pi0=.8 if g0 else .2;a0=bool(valid and rng.random()<pi0);a1=False;p1=0.;g1=False;feat=None;z1=None;s1=None;rho=1.;tapes=rng.choice(32,size=8,replace=False);times=rng.integers(128,size=8)
      if a0:
       feat,z1=p.scout(i,b,rep);s1=score(models[0][1],feat);g1=s1>0;p1=.8 if g1 else .2;a1=bool(rng.random()<p1);rho=float(a1==g1)/.8
      route=int(a0)+int(a1);r,used,seen=p.settle(i,b,rep,route,tapes,times);U=float(np.mean(seen));traj['visits']+=1;traj['route'+str(route)]+=1;traj['billed_steps']+=r[1];traj['application_outcomes']+=len(seen);traj['nonzero_task_feedback']+=sum(v!=0 for v in seen)
      ff.write(enc(dict(batch=f,case=int(i),root=int(rt[i]),b=b,rep=rep,eligible=valid,first=[s0,pi0,a0],left_read=z1,second=[s1,p1,a1] if a0 else None,route=route,committed=r,application_tapes=tapes,clock=times,actually_used=used,actually_seen=seen))+'\n')
      if valid:records.append((int(rt[i]),route,U,x,feat,(a0-pi0)/(pi0*(1-pi0))*rho,(a1-p1)/(p1*(1-p1)) if a0 else None,1./nc[iv[i]]))
   rts=np.array([v[0] for v in records]);lev=np.array([v[1] for v in records]);values=np.array([v[2] for v in records]);corrupt,moved=swap(rts,lev,values)
   for j,values0 in enumerate((values,corrupt)):
    for row,u in zip(records,values0):
     _,_,_,x,z,fac0,fac1,w=row;yy=u-oldmean;a=mem[j][0];a[0].append(x);a[1].append(fac0*yy);a[2].append(w)
     if z is not None:
      a=mem[j][1];a[0].append(z);a[1].append(fac1*yy);a[2].append(w)
    models[j]=[bankfit(*a) for a in mem[j]]
   sy+=values.sum();nn+=len(values);oldmean=float(sy/nn);history.append([ms.copy() for ms in models]);stats.append(dict(batch=f,eligible_roots=len(set(rts)),all_roots=len(set(rt[fold==f])),eligible=len(records),corrupted_labels_assigned_from_other_root=moved,preweights=coef_before,postweights=hashlib.sha256(enc(models[0]).encode()).hexdigest(),ct=traj))
 lock=dict(utc=time.time(),history=history,stats=stats,seed=44476823,training=dig(N/'practice'/'done.json'),protocol=dig(N/'FACTUAL.md'),logged=dig(path),source=dig(Path(__file__)));wr(out/'lock.json',lock);print(enc(dict(roots=len(ur),eligible_used=nn,counts=sum((s['ct'] for s in stats),Counter()))),flush=True)
if __name__=='__main__':main()
