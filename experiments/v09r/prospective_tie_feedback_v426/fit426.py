from model426 import *
GRID=np.array([0.,.25,.5,.75,1.]);IA,IB=np.where(~np.eye(6,dtype=bool))
def sample(arg):
 srcname,i,o=arg;src,tr=(P23/'practice1',P23/'trace_new') if srcname=='cal' else (P25/'practice1',P25/'trace1')
 z,X=loadpart(src,tr,i);eq=loadall();B=eq[0];rf=Forecaster();N=oldactor(False);C=learned(False);R=loader(False);W=weights421(False);ix=np.flatnonzero(z['fund']&(z['inc']==0));E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);records=[]
 for lo in range(0,len(ix),48):
  ids=ix[lo:lo+48];pp=parents(N,C,R,W,B,*[z[n][ids] for n in ('root','px','stats','inc','first','receipt')])
  for a,p in zip(ids,pp):
   j=p['J'];O=z['O'][a];x=X[a];k4=int(O[0,j]);v=initial424(eq,p,k4,x[0,j],0);q=v['q'];tt=p['s'] if not q else 1-p['s'];k5=int(O[1,tt]);bb=disposition(v,k5,x[1,tt],B)
   if not (bb['primary'] or bb['agree']):continue
   c=rf.issue(E[a],p['j'],k4,q,k5,x[1,tt],bb['m']);rule=rf.rules[c['rule']];cube=event(x[2:8,tt],rule);signs=DU[O[2:8,tt]];pair=(signs[IA]==0)&(signs[IB]==0);cnt=np.bincount((3*cube[IA]+cube[IB])[pair],minlength=9).reshape(3,3);h=int(fingerprint(x[8:12,tt],rule));y=float(z['Y'][a,:,tt].mean());records.append((z['id'][a],int(bb['primary']),c['can'],h,y,c['m'],np.array(c['pr']),np.array(c['L']),np.array(c['u']),cnt))
 keys='ids primary can truth y m pr L u count'.split();f=o/f'{srcname}_{i}.npz';np.savez_compressed(f,**{k:np.array(vv) for k,vv in zip(keys,zip(*records))});return dict(tag=srcname,i=i,available=len(ix),n=len(records),sha=sha(f))
def arr(o,k):return {n:np.concatenate([np.load(o/f'{k}_{i}.npz')[n] for i in range(8)],0) for n in 'ids primary can truth y m pr L u count'.split()}
def evaluate(r,tau):
 L=r['L'];pr=r['pr'];u=r['u'];m=r['m'];p=pr[:,:,None,None]*L**tau;p/=p.sum(1,keepdims=True);winner=p.argmax(1);n,x,y=np.indices(winner.shape);wh=np.minimum(winner,1);bf=tau*np.log(L[n,wh,x,y]/L[n,1-wh,x,y]);gate=r['can'][:,None,None]&(x!=2)&(y!=2)&(winner<2)&(p.max(1)>=.6)&(bf>=np.log(2));delta=((p-pr[:,:,None,None])*u[:,:,None,None]).sum(1)*gate;return p,gate,delta
def weights(r,balance):
 root=r['ids'];st=r['primary'];w=np.zeros(len(root))
 for s in (0,1) if balance else (None,):
  mask=np.ones(len(root),bool) if s is None else st==s;_,j,ct=np.unique(root[mask],return_inverse=True,return_counts=True);z=1/ct[j];w[mask]=z/z.sum()/(2 if balance else 1)
 return w
def proc_loss(r,tau):
 p,_,_=evaluate(r,tau);a=np.arange(len(p));score=-np.log(p[a,r['truth']]);w=weights(r,False)[:,None,None]*r['count']/30*r['can'][:,None,None];w[:,2,:]=0;w[:,:,2]=0
 return float((w*score).sum()/w.sum()) if w.sum() else None
def utility(r,tau,kap,beta=None):
 p,g,d=evaluate(r,tau);y=r['y'][:,None,None];m=(kap/(kap+2))*r['m'][:,None,None];w=weights(r,True)[:,None,None]*r['count']/30;num=float(np.sum(w*d*(y-m)));den=float(np.sum(w*d*d));raw=num/den if den else 0.;b=float(np.clip(raw,0,1)) if beta is None else beta
 return b,dict(unconstrained_fit=raw,numerator=num,denominator=den,direct_mse=float(np.sum(w*(y-m)**2)/w.sum()),updated_mse=float(np.sum(w*(y-m-b*d)**2)/w.sum()),pre_separable_rows=int(r['can'].sum()),rows_any_accepted_pair=int((((r['count']*g).sum((1,2)))>0).sum()),actual_tie_pair_weight_in_accepted=float(np.sum(w*g)/w.sum()))
def main():
 o=P26/'fit';tm=time.monotonic();base=read(o/'library.json');assert base['complete'];tasks=[(tag,i,o) for tag in ('cal','check') for i in range(8)]
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(sample,tasks))
 a=arr(o,'cal');b=arr(o,'check');kap=kappa();losses=[proc_loss(a,float(t)) for t in GRID];tau=float(GRID[min(range(len(GRID)),key=lambda i:losses[i] if losses[i] is not None else float('inf'))]);beta,tr=utility(a,tau,kap);_,va=utility(b,tau,kap,beta)
 allids=[]
 for src in (V21/'practice1',P22/'practice1',P23/'practice1',P25/'practice1'):allids.append(np.unique(np.concatenate([np.load(src/f'data_{i}.npz')['id'] for i in range(8)])))
 assert all(not np.intersect1d(l,r).size for j,l in enumerate(allids) for r in allids[j+1:]);np.savez_compressed(o/'training_ids.npz',ids=np.concatenate(allids))
 d=dict(complete=True,kappa=kap,tau=tau,beta=beta,calibration_roots=len(np.unique(a['ids'])),check_roots=len(np.unique(b['ids'])),unique_archive_roots=[len(u) for u in allids],archive_overlap=0,calibration_rows=len(a['ids']),check_rows=len(b['ids']),calibration_disputes=int(a['primary'].sum()),check_disputes=int(b['primary'].sum()),temperatures=GRID.tolist(),calibration_H_logloss=losses,check_H_logloss=[proc_loss(b,float(t)) for t in GRID],train=tr,check=va,library=sha(o/'library.json'),allids_sha=sha(o/'training_ids.npz'),versions={n:sha(P26/n) for n in ('PROTOCOL.md','MODEL.md','archive426.py','source426.py','fit426.py','model426.py')},workers=rs,wall=time.monotonic()-tm);dump(o/'model.json',d);print({n:d[n] for n in ('tau','beta','calibration_rows','check_rows','train','check')},flush=True)
if __name__=='__main__':main()
