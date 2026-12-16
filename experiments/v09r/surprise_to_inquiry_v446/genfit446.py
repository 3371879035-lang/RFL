from basis446 import *
def load_train():
 rs=[]
 for s in rd(BASE/'examples'/'done.json')['shards']:
  i=s['i'];fn=BASE/'examples'/f'memory_{i}.npz';dn=V445/'practice_b'/f'data_{i}.npz';assert dig(fn)==s['sha'] and dig(dn)==s['old']
  with np.load(fn) as p,np.load(dn) as z:
   a=dict(p);assert np.array_equal(a['rt'],z['rt']);a.update({k:z[k] for k in ('y','L','D','mem')});rs.append(a)
 return {k:np.concatenate([a[k] for a in rs]) for k in rs[0]}
def scramble(E,mem,rt,f):
 out=E.copy();moved=0;keys={}
 for i,row in enumerate(mem):
  if row[0]!=0:keys.setdefault((int(f[i]),int(row[0]),int(row[4]),int(row[6])),[]).append(i)
 for g in keys.values():
  a=np.array(g);order=np.argsort([hh('mix446:'+str(r)) for r in rt[a]],kind='stable');k=a[order];count=np.unique(rt[k],return_counts=True)[1];shift=count.max()
  if 2*shift>len(k):continue
  j=np.roll(k,int(shift));assert np.all(rt[k]!=rt[j]);out[k,:,2:]=E[j,:,2:];moved+=len(k)
 return out,moved
def pairfeat(E,i,j):
 return np.concatenate([.5*(E[...,i,:]+E[...,j,:]),.5*(E[...,i,:]-E[...,j,:])],axis=-1)
def initarr(d):
 return dict(B=np.empty((24,d,4)),scale=np.empty((24,d)),U=np.zeros((4,24,4,DE,d)),g=np.empty((4,24,6)),gate=np.zeros((4,24,6,DE*2)))
def fit():
 o=BASE/'generator';o.mkdir();tt=time.time();d=load_train();rt=np.repeat(d['rt'],2);rts,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);w=1/ct[iv];f=np.array([hh('gen446:'+str(r))%4!=0 for r in rt]);v=~f;wf=w[f]/w[f].sum();wv=w[v]/w[v].sum();mem=d['mem'].reshape(-1,7);I=mem[:,5];E=d['E'].reshape(-1,4,DE);B,moved=scramble(E,mem,rt,f);S=E.copy();S[:,:,2:]=0;Es=[E,E,S,B]
 Y=d['y'][:,:,1::2].mean(2).reshape(-1,4);R=Y-Y[np.arange(len(Y)),I,None]-d['prior'].reshape(-1,4);assert np.allclose(R[np.arange(len(R)),I],0)
 output={}
 for lab in ('L','D'):
  raw=d[lab].reshape(len(rt),16,24,-1);mu=d[lab+'0'].reshape(len(rt),24,-1);D=raw.shape[-1];arr=initarr(D)
  for q in range(24):
   x=raw[:,:,q,:]-mu[:,None,q,:];scale=np.sqrt(wf@(x[f]**2).mean(1)+.05);x/=scale;arr['scale'][q]=scale;M=x.mean(1);XX=np.swapaxes(x,1,2)@x/16
   cov=(wf@XX[f].reshape(f.sum(),-1)).reshape(D,D);base=np.linalg.solve(cov+.25*np.eye(D),M[f].T@(wf[:,None]*R[f]));arr['B'][q]=base
   sharedg=[]
   for k,F in enumerate(Es):
    diffs=[]
    for a in range(4):
     u=arr['U'][k,q,a]
     if k:
      ef=F[f,a];ee=(ef[:,:,None]*ef[:,None,:]).reshape(f.sum(),DE*DE);AA=(ee.T@(wf[:,None]*XX[f].reshape(f.sum(),D*D))).reshape(DE,DE,D,D).transpose(0,2,1,3).reshape(DE*D,DE*D)
      tar=M[f]*R[f,a,None]-XX[f]@base[:,a];u[:]=np.linalg.solve(AA+.75*np.eye(DE*D), (ef.T@(wf[:,None]*tar)).ravel()).reshape(DE,D)
     diffs.append(base[:,a]+F[v,a]@u)
    for j,(a,b) in enumerate(AP):
     th=diffs[a]-diffs[b];actual=R[v,a]-R[v,b];g=2*actual*(M[v]*th).sum(1)-np.einsum('nd,nde,ne->n',th,XX[v],th)
     if k==0:
      sharedg.append(g);arr['g'][0,q,j]=wv@g;continue
     feat=pairfeat(F[v],a,b);mx=wv@feat;T=feat-mx;delta=g-sharedg[j];m0=wv@delta;coef=np.linalg.solve(T.T@(wv[:,None]*T)+.5*np.eye(T.shape[-1]),T.T@(wv*(delta-m0)));arr['gate'][k,q,j]=coef;arr['g'][k,q,j]=arr['g'][0,q,j]+m0-mx@coef
  output.update({lab+k:a for k,a in arr.items()})
 p=o/'heads.npz';np.savez_compressed(p,**output);m=dict(utc=time.time(),seconds=time.time()-tt,train_roots=len(set(rt[f])),held_roots=len(set(rt[v])),overlap=len(set(rt[f])&set(rt[v])),visits=len(rt),real_inquiries=int(np.sum(E[:,0,0])),shuffled_other_root=moved,code=dig(Path(__file__)),model=dig(BASE/'MODEL.md'),examples=dig(BASE/'examples'/'done.json'),weights=dig(p));wr(o/'lock.json',m);print(enc(m),flush=True)
if __name__=='__main__':fit()

