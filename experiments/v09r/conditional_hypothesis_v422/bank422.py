from source422 import *
from public422 import key_input,FN
from actor418 import DU
def main():
 dest=P22/'bank';dest.mkdir();src=V21/'practice1';meta=read(P22/'trace_archive'/'done.json');keys=[];Xs=[];Os=[];Ys=[];ids=[]
 for a in meta['workers']:
  i=a['i'];f=src/f'data_{i}.npz';pf=P22/'trace_archive'/f'p_{i}.npz';assert sha(f)==a['oldsha'] and sha(pf)==a['sha']
  with np.load(f) as z,np.load(pf) as trace:
   s=z['first'];r=z['root'];n=len(r);order=np.stack((s,1-s),1);keys.append(key_input(r,z['px'],z['stats'],s,z['receipt'],z['inc']));Xs.append(np.take_along_axis(trace['X'],order[:,None,:,None],axis=2));Os.append(DU[np.take_along_axis(z['O'],order[:,None,:],axis=2)].astype(np.int8)+2);Ys.append(np.take_along_axis(z['Y'].mean(1),order,axis=1));ids.extend(int(a) for a in z['id'])
 keys=np.concatenate(keys);X=np.concatenate(Xs);O=np.concatenate(Os);Y=np.concatenate(Ys);m=keys.mean(0);sc=np.maximum(.10,keys.std(0));W=(keys-m)/sc;_,eig=np.linalg.eigh(W.T@W/len(W));proj=eig[:,-24:].copy();emb=W@proj
 # Boundaries come from discovery traces, not outcome labels; use gaps between truly observed values.
 cuts=[];features=[]
 for j in range(X.shape[-1]):
  allv=X[:,:6,:,j].reshape(-1);u=np.unique(allv)
  if len(u)<2:continue
  if len(u)<=10:ix=np.arange(len(u)-1)
  else:
   ranks=np.quantile(allv,[.1,.3,.5,.7,.9]);ix=np.unique(np.r_[np.searchsorted(u,ranks,side='right')-1,np.round(np.quantile(np.arange(len(u)-1),[.2,.5,.8])).astype(int)]);ix=ix[(ix>=0)&(ix<len(u)-1)]
  for k in ix:features.append(j);cuts.append((float(u[k])+float(u[k+1]))*.5)
 features=np.array(features,np.int16);cuts=np.array(cuts,np.float32);bits=X[...,features]>cuts
 model=dest/'memory.npz';np.savez_compressed(model,m=m,sc=sc,PCA=proj,emb=emb,features=features,cuts=cuts,bits=np.packbits(bits,axis=-1),O=O,Y=Y.astype(np.float32))
 dump(dest/'done.json',dict(complete=True,roots=len(O),distinct_numeric_ids=len(set(ids)),source=sha(P22/'trace_archive'/'done.json'),sha=sha(model),literals=len(cuts),fields=FN,counts=[len(O)*12*2,len(O)*24*2],versions={n:sha(P22/n) for n in ('public422.py','bank422.py')}));print('archive',len(O),len(cuts),model.stat().st_size,flush=True)
if __name__=='__main__':main()
