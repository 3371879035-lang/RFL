from archive443 import *
def loadz(ph,names=None):
 o=H/ph;d=rd(o/'done.json');parts=[]
 for s in d['shards']:
  p=o/f"data_{s['i']}.npz";assert dig(p)==s['sha']
  with np.load(p) as z:parts.append({k:z[k] for k in (names or z.files)})
 return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
def pfit(d,quarter):
 rt=d['rt'];N=len(rt);fold=np.array([hh('learn443:'+str(r))%10 for r in rt]);dose=np.array([hh('dose443:'+str(r))%4==0 for r in rt]) if quarter else np.ones(N,bool);group=[np.flatnonzero(dose&m) for m in (fold<4,(fold>=4)&(fold<8),fold>=8)];inv=np.unique(rt,return_inverse=True,return_counts=True);ww=1/inv[2][inv[1]];valid=d['valid'];w=ww[:,None,None]*valid;weights=lambda m:w[m]/w[m].sum()
 il,ir,ic=group;loss=(d['loss'][il]*weights(il)[...,None]).sum((0,1,2));gi=min(range(len(GAM)),key=lambda i:(loss[i],abs(GAM[i])));X=d['x'][...,gi,:];tau=effects(d,gi);wrap=lambda m: (X[m].reshape(-1,X.shape[-1]),tau[m].reshape(-1),weights(m).reshape(-1))
 x,y,wt=wrap(ir);q,z,wc=wrap(ic);xm=wt@x;sd=np.sqrt(wt@(x-xm)**2);sd[sd<1.e-8]=1.;std=(x-xm)/sd;yst=wt@y;A=std.T@(wt[:,None]*std);up=std.T@(wt*(y-yst));preds=[q[:,1],np.full(len(q),yst)];models=[None,None]
 for l in (.01,.1,1.,10.):
  coef=np.linalg.solve(A+l*np.eye(len(xm)),up);models.append(coef);preds.append(yst+((q-xm)/sd)@coef)
 errs=np.array([wc@(a-z)**2 for a in preds]);j=int(errs.argmin());coef=models[j];model=dict(gi=gi,gamma=float(GAM[gi]),kind=j,mu=float(yst),xm=xm.tolist(),sd=sd.tolist(),coef=None if coef is None else coef.tolist())
 meta=dict(part_roots=[len(set(rt[m])) for m in group],part_cases=[len(m) for m in group],valid_read_count=int(valid[il].sum()),nll_grid=loss.tolist(),bid_errors=errs.tolist(),mean_practice_tau=yst,selected=model,valid_ratio=valid.mean(),doses=quarter);return model,meta
def effects(d,gi):
 N=len(d['rt']);Y=d['y'].mean(2);ar=np.arange(N)[:,None,None];b=np.arange(2)[None,:,None];A=d['variants'][...,gi,:];O=d['O'];base=Y[np.arange(N)[:,None],np.arange(2)[None,:],d['inc'][:,None]][:,:,None];return (1-A[...,1]/B)*(Y[ar,b,A[...,0]]-base)-(1-O[...,1]/B)*(Y[ar,b,O[...,0]]-base)
def pred(x,m):
 if m['kind']==0:return x[...,1]
 if m['kind']==1:return np.zeros(x.shape[:-1])+m['mu']
 return m['mu']+((x-np.asarray(m['xm']))/np.asarray(m['sd']))@np.asarray(m['coef'])
class Buyer:
 def __init__(self):
  self.s=rd(H/'fit'/'lock.json');self.m=self.s['full']['selected'];self.g=self.m['gi'];p=H/'fit'/'partners.npy';assert dig(p)==self.s['partner_sha'];self.y=np.load(p)
 def predict(self,x):return float(pred(x,self.m))
 def partner(self,i,n,r):
  y=self.y[hh(f'foreign443:{i}:{n}:{r}')%len(self.y)];return int(y[0]),y[1:-1],float(y[-1])
def main():
 tt=time.time();o=H/'fit';o.mkdir();d=loadz('practice');full,fm=pfit(d,False);qtr,qm=pfit(d,True);pool=[]
 for r in sorted(set(d['rt'].tolist())):
  loc=np.argwhere((d['rt']==r)[:,None,None]&d['valid'])
  if len(loc):i,b,t=loc[hh('p443:'+str(r))%len(loc)];pool.append(d['code'][i,b,t])
 a=o/'partners.npy';assert not a.exists();np.save(a,np.asarray(pool));info=dict(utc=time.time(),seconds=time.time()-tt,full=fm,quarter=qm,partner_sha=dig(a),partners=len(pool),practice=dig(H/'practice'/'done.json'),source=dig(Path(__file__)),spec=dig(H/'FIT.md'));wr(o/'lock.json',info);print(enc(dict(full=[full['gamma'],full['kind']],quarter=[qtr['gamma'],qtr['kind']],roots=fm['part_roots'],nll=fm['nll_grid'],partners=len(pool))),flush=True)
if __name__=='__main__':main()

