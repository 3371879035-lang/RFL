from infra410 import *
from reader410 import bfeat,relation,core,interact,H,markers
def loadset(path):
 with np.load(path,allow_pickle=False) as d:return {k:d[k] for k in d.files}
class Reg:
 def __init__(self,dim,pen):self.A=pen*np.eye(dim);self.b=np.zeros(dim)
 def add(self,x,y):
  self.A+=x.T@x;self.b+=x.T@y
 def coeff(self):return np.linalg.solve(self.A,self.b)
def train(dataset,output):
 D=dataset;N=len(D['p']);assert len(np.unique(D['ids']))==N
 good=D['oc']>=0;live=good.any(2);Y=np.einsum('nt,nta->na',live,D['y'])/live.sum(1)[:,None];delta=Y-D['p'];F=np.stack([bfeat(*v) for v in zip(D['x'],D['m'],D['p'])])
 def solve(ix):
  reg=Reg(F.shape[-1],3.);reg.add(F[ix].reshape(-1,F.shape[-1])/np.sqrt(6),delta[ix].ravel()/np.sqrt(6));return reg.coeff()
 fold=D['wave']%2;base=solve(np.ones(N,dtype=bool));offpred=np.empty_like(Y)
 for k in (0,1):
  test=fold==k;assert test.any() and (~test).any();offpred[test]=D['p'][test]+F[test]@solve(~test)
 regs={};store={n:[[],[]] for n in ('own','other','common')};library=[];obs=[];roots=[]
 def add(n,x,y):store[n][0].append(x);store[n][1].append(y)
 def flush():
  for n,(xx,yy) in store.items():
   u=np.concatenate(xx);v=np.concatenate(yy)
   if n not in regs:regs[n]=Reg(u.shape[1],2.)
   regs[n].add(u,v);xx.clear();yy.clear()
 for n in range(N):
  xx,mm,p=D['x'][n],D['m'][n],D['p'][n];oc=D['oc'][n];ts,qs=np.where(oc>=0);no=len(qs);rel=relation(xx,mm,p)[qs];idx=np.arange(no);sel=oc[ts,qs];mu=(mm@H)[qs]
  raw=core(H[sel]-mu,D['dh'][n,ts,qs]);f=interact(rel,raw);ys=D['y'][n,ts]-offpred[n]
  others=(np.arange(6)[None,:]!=qs[:,None]);sw=np.sqrt(no);ow=np.sqrt(no*5)
  add('own',f[idx,qs]/sw,ys[idx,qs]/sw);add('other',f[others]/ow,ys[others]/ow);add('common',raw[others]/ow,ys[others]/ow)
  donor=np.where(oc[0]>=0)[0];library.append(markers(xx,mm)[donor]);obs.extend(oc[0,donor]);roots.extend([D['ids'][n]]*len(donor))
  if n%16==15 or n+1==N:flush()
 with output.open('xb') as fh:np.savez_compressed(fh,base=base,**{k:r.coeff() for k,r in regs.items()},library=np.concatenate(library),memory_obs=np.array(obs),memory_root=np.array(roots))
 return dict(roots=N,real_first_observations=int(good.sum()),folds=np.bincount(fold),weighted_roots=N,dimensions={k:len(v.b) for k,v in regs.items()})
def worker(args):
 i,old,new,out=args;st=time.monotonic();md=out/'models'/str(i);md.mkdir();res={}
 for k in 'UT':
  f1=old/'models'/str(i)/(k+'.npz');f2=new/'models'/str(i)/(k+'.npz');a=loadset(f1);b=loadset(f2);mer={k:np.concatenate([a[k],b[k]]) for k in a}
  res[k]=dict(archive=train(a,md/(k+'_archive.npz')),full=train(mer,md/(k+'_full.npz')),inputs=[sha(f1),sha(f2)])
 dump(md/'training.json',res);return dict(i=i,seconds=time.monotonic()-st,metadata=res)
def main():
 mode,old,new,name=sys.argv[1:5];ids=modes(mode);a=HERE/old;b=HERE/new;assert all(read(f/'exit.json')['complete'] and read(f/'start.json')['mode']==mode for f in (a,b));out=begin_out(name);st=time.monotonic()
 dump(out/'start.json',dict(mode=mode,sources=ids,sets=[old,new],sha={n:sha(HERE/n) for n in ('PROTOCOL.md','MODEL.md','reader410.py','prepare410.py','fit410.py')}))
 with ProcessPoolExecutor(len(ids)) as pool:rr=list(pool.map(worker,[(i,a,b,out) for i in ids]))
 dump(out/'exit.json',dict(complete=True,workers=rr,wall=time.monotonic()-st));print([(z['i'],z['seconds']) for z in rr],flush=True)
if __name__=='__main__':main()

