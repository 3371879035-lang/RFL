from source423 import *
from actor423 import ranks
if __name__=='__main__':
 meta=read(P22/'trace_archive'/'done.json');hh=[];ids=[]
 for r in meta['workers']:
  f=V21/'practice1'/f"data_{r['i']}.npz";assert sha(f)==r['oldsha']
  with np.load(f) as z:
   s=z['first'];order=np.stack((s,1-s),1);Y=np.take_along_axis(z['Y'],order[:,None,:],axis=2);hh.append(np.stack((Y[:,:12].mean(1),Y[:,12:].mean(1)),1));ids.extend(z['id'].tolist())
 yy=np.concatenate(hh).astype('f');bank=P22/'bank'/'memory.npz';assert sha(bank)==read(P22/'bank'/'done.json')['sha'];np.testing.assert_allclose(yy.mean(1),np.load(bank)['Y'],atol=1e-7);d=P23/'bank';d.mkdir();f=d/'halves.npz';np.savez_compressed(f,Y=yy);dump(d/'done.json',dict(complete=True,sha=sha(f),roots=len(yy),unique_ids=len(set(ids)),memory=sha(bank),archive=sha(P22/'trace_archive'/'done.json')));print(len(yy))
