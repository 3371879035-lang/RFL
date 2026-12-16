from basis446 import *
def load(ph,keys):
 ph='practice_valid' if ph=='practice' else ph;meta=rd(BASE/ph/'done.json');arr=[]
 for s in meta['shards']:
  p=BASE/ph/f"data_{s['i']}.npz";assert dig(p)==s['data']
  with np.load(p) as d:arr.append({k:d[k] for k in keys})
 return {k:np.concatenate([z[k] for z in arr]) for k in keys}
def inputs(X,E,k):
 if k==0:return X[...,0,:]
 D=X[...,k,:]-X[...,0,:];e=np.concatenate([E[...,0,:2],np.sqrt(np.mean(E[...,2:]**2,axis=-2))],axis=-1);e=e[...,:2] if k==2 else e
 return np.concatenate([D,X[...,0,:],e,D[...,:3]*(e[...,1:2] if k==2 else e[...,2:3])],axis=-1)
def value(m,x):
 return m['b']+((x-np.asarray(m['m']))/np.asarray(m['s']))@m['coef']
def reg(x,y,w,tr,va):
 p=w[tr]/w[tr].sum();t=x[tr];m=p@t;s=np.sqrt(p@(t-m)**2);s[s<1e-8]=1.;D=(t-m)/s;b=float(p@y[tr]);A=D.T@(p[:,None]*D);z=D.T@(p*(y[tr]-b));q=w[va]/w[va].sum();options=[]
 for lam in (-1,.25,1.,4.):
  c=np.zeros(len(m)) if lam<0 else np.linalg.solve(A+lam*np.eye(len(m)),z);model=dict(b=b,m=m.tolist(),s=s.tolist(),coef=c.tolist(),lam=lam);err=float(q@(value(model,x[va])-y[va])**2);options.append((err,model))
 j=min(range(len(options)),key=lambda h:options[h][0]);out=options[j][1];out['validation_mse']=[p0[0] for p0 in options];return out
def routes(g,X,E,same,eligible,arm,dose='full'):
 k=KEYS.index(arm);gp=float(value(g[dose][0],inputs(X,E,0)));de=0. if not k or same[k] else float(value(g[dose][k],inputs(X,E,k)));prices=np.array([0.,gp,gp+de]);j=int(np.argmax(prices)) if eligible else 0;return (k+1 if j==2 else j),[gp,de]
def main():
 out=BASE/'buyer';out.mkdir();tt=time.time();d=load('practice',('rt','y','X','E','same','valid','first','route'));r=d['rt'];rt=np.repeat(r,2);ur,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);w=1/ct[iv];f=np.array([hh('buyer446:'+str(k))%4!=0 for k in rt]);dose=np.array([hh('dose446:'+str(k))%4==0 for k in rt]);x=d['X'].reshape(len(rt),4,-1);e=d['E'].reshape(len(rt),4,DE);s=d['same'].reshape(len(rt),4);go=d['valid'].ravel();Y=d['y'].mean(2).reshape(-1,4);a=np.arange(len(rt));R=d['route'].reshape(len(rt),5,4);I=d['first'][...,0].ravel();raw=Y[a[:,None],R[...,0]];H=raw-R[...,1]/B*np.maximum(0,raw-Y[a,I,None]);models={};counts={}
 for name,use in [('full',np.ones(len(rt),bool)),('quarter',dose)]:
  models[name]=[];counts[name]=[]
  for k in range(4):
   active=go&use;xx=inputs(x,e,k);yy=H[:,k+1]-H[:,int(k!=0)];tr=active&f;va=active&~f
   mod=reg(xx,yy,w,tr,va);models[name].append(mod);counts[name].append([len(set(rt[tr])),len(set(rt[va])),int(tr.sum()),int(va.sum()),int((~s[:,k]&active).sum())])
 meta=dict(utc=time.time(),seconds=time.time()-tt,models=models,counts=counts,total_roots=len(ur),quarter_roots=len(set(rt[dose])),code=dig(Path(__file__)),practice=dig(BASE/'practice_valid'/'done.json'),generator=dig(BASE/'generator'/'lock.json'));wr(out/'lock.json',meta);print(enc(meta['counts']))
if __name__=='__main__':main()

