from reason425 import *
from parent422 import parents
from itertools import combinations
def disposition(v,k,x,B):
 q=v['q'];b=int(apply(features(x,B.features,B.cuts),v['rule']));af=v['full'][b][k];ae=v['eight'][b][k];return dict(k=int(k),b=b,af=int(af),ae=int(ae),m=float(v['d0'][b][k]),primary={af,ae}=={-1,q},agree=af==ae and ae in (-1,q))
def choose_stratum(a,coin):
 return 1 if a['primary'] else (2 if a['agree'] and coin%12==0 else 0)
def public_coin(i,w,k,u,salt=0):
 # Stable exogenous routing and subsampling; no numeric case identity as a policy feature.
 import hashlib
 return int.from_bytes(hashlib.blake2s(f'{i}/{w}/{k}/{u}/{salt}'.encode(),digest_size=4).digest(),'big')
def kappa():
 g=read(P24/'dispute_fit'/'model.json')['gamma_actual']['value'];return (1-g)/g
def fit_one(arg):
 i,o=arg;src=P25/'practice1';z,X=loadpart(src,P25/'trace1',i);rd=Reader();M=oldactor(False);C=learned(False);R=loader(False);W=weights421(False);eq=loadall();B=eq[0];kap=kappa();idx=np.flatnonzero(z['fund'] & (z['inc']==0));E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);mats=[];meta=[];II,JJ=np.where(~np.eye(10,dtype=bool))
 for lo in range(0,len(idx),40):
  ux=idx[lo:lo+40];p=parents(M,C,R,W,B,*[z[n][ux] for n in ('root','px','stats','inc','first','receipt')])
  for u,a in zip(ux,p):
   ob=z['O'][u];x=X[u];s=a['s'];j=a['J'];k4=int(ob[0,j]);v=initial424(eq,a,k4,x[0,j],0);q=v['q'];tar=s if not q else 1-s;k5=int(ob[1,tar]);b=disposition(v,k5,x[1,tar],B)
   if not (b['primary'] or b['agree']):continue
   card=rd.prepare(E[u],a['j'],k4,q,k5,b['m']);y=float(z['Y'][u,:,tar].mean());G=np.zeros((4,4))
   for qq,ix in enumerate((tar,1-tar)):
    e6,e7=glimpse_array(rd,card,qq,ob[2:,ix],x[2:,ix],ob[2:,tar],x[2:,tar]);h=heads(card,qq,e6[II],e7[JJ],kap);hh=np.column_stack((h,np.full(len(h),-y)));G+=hh.T@hh/(2*len(hh))
   mats.append(G);meta.append((z['id'][u],z['window'][u],int(b['primary']),card['ask'],int(card['arms'][card['ask']]['ok'])))
 f=o/f'part_{i}.npz';np.savez_compressed(f,gram=np.asarray(mats),meta=meta);return dict(i=i,N=int(len(idx)),used=len(meta),sha=sha(f))
def glimpse_array(rd,c,which,raw6,x6,raw7,x7):
 r=rd.rules[c['arms'][which]['r']];return raw6.astype(int)+8*(x6[:,r['field']]>r['cut']),raw7.astype(int)+8*(x7[:,r['field']]>r['cut'])
def solve(g):
 H=g[:3,:3];b=g[:3,3];sol=[]
 for k in (1,2,3):
  for sub in combinations(range(3),k):
   a=np.array(sub);h=H[np.ix_(a,a)];K=np.block([[h,np.ones((k,1))],[np.ones((1,k)),np.zeros((1,1))]]);v=np.linalg.lstsq(K,np.r_[-b[a],1],rcond=None)[0][:-1]
   if v.min()>=-1e-9:
    w=np.zeros(3);w[a]=v;ww=np.r_[w,1];sol.append((float(ww@g@ww),w))
 return min(sol,key=lambda x:x[0])[1]
def main():
 o=P25/'fit1';o.mkdir();tm=time.monotonic()
 with ProcessPoolExecutor(8) as ex:rs=list(ex.map(fit_one,[(i,o) for i in range(8)]))
 G=np.concatenate([np.load(o/f'part_{i}.npz')['gram'] for i in range(8)]);M=np.concatenate([np.load(o/f'part_{i}.npz')['meta'] for i in range(8)]);held=M[:,1]%5==4;valid_ids=np.unique(M[held,0]);train=(~held)&(~np.isin(M[:,0],valid_ids));assert not np.intersect1d(M[train,0],valid_ids).size
 def grouped(mask):
  ix=np.where(mask)[0];_,freq=np.unique(M[ix,0],return_counts=True);ids,ct=np.unique(M[ix,0],return_counts=True);mass=1/ct[np.searchsorted(ids,M[ix,0])];k=M[ix,2];M0=[np.average(G[ix][k==s],axis=0,weights=mass[k==s]) for s in (0,1)];return (M0[0]+M0[1])/2
 g=grouped(train);w=solve(g);weights={n:np.r_[h,1] for n,h in dict(direct=[1,0,0],signed=[0,1,0],full=[0,0,1],mix=w).items()};evaluation={}
 for tag,mask in [('fit',train),('check',held)]:
  gg=grouped(mask);evaluation[tag]=dict(rows=int(mask.sum()),roots=len(np.unique(M[mask,0])),primary=int(M[mask,2].sum()),other=int(M[mask,3].sum()),nonnull=int(M[mask,4].sum()),MSE={k:float(v@gg@v) for k,v in weights.items()})
 idsA=np.unique(np.concatenate([np.load(V21/'practice1'/f'data_{i}.npz')['id'] for i in range(8)]));idsB=np.load(P25/'library'/'bank.npz')['ids'];idsC=np.unique(np.concatenate([np.load(P25/'practice1'/f'data_{i}.npz')['id'] for i in range(8)]));assert not np.intersect1d(idsA,idsC).size and not np.intersect1d(idsB,idsC).size
 dump(o/'model.json',dict(complete=True,weights=w.tolist(),objective='equal primary and agreed strata, equal possible questions, one mass per numeric root per stratum; all 90 ordered unequal draws per probe per recorded case',kappa=kappa(),workers=rs,C_roots=len(idsC),C_A_B_overlap=0,train_check_overlap=0,omitted_train_rows_overlapping_check=int(((~held)&(~train)).sum()),evaluation=evaluation,library=sha(P25/'library'/'library.json'),versions={n:sha(P25/n) for n in ('reason425.py','fit425.py','archive425.py','PROTOCOL.md')},wall=time.monotonic()-tm));print(w.tolist(),evaluation,flush=True)
if __name__=='__main__':main()
