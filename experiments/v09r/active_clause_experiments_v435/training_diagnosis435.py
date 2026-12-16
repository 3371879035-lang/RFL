"""Longer optimization versus learning a reusable way to read a new intervention, on fixed acquisition history only."""
from env435 import HOME,rd,wr,digest
import numpy as np
def main():
 f=rd(HOME/'fit'/'done.json');F=np.load(HOME/'fit'/'ids.npz');ad=[]
 for i in range(8):
  with np.load(HOME/'experience'/f'part_{i}.npz') as z:ad.append((z['ids'],z['x'],z['z']))
 ids,x,z=(np.concatenate([a[k] for a in ad]) for k in range(3));u,ix=np.unique(ids,return_index=True);x=x[ix];z=z[ix];idx=np.arange(len(x));tr=np.isin(u,F['train']);assert np.all(tr|np.isin(u,F['dev']));B=(z.reshape(-1,3,8,2,2)//12!=4).any(2)@np.array([1,2]);rec=[]
 for r in f['rows']:
  with np.load(HOME/'fit'/r['file']) as md:
   v=(x-md['mu'])/md['sd']
   for l in range(2):v=np.tanh(v@md['W'+str(l)]+md['b'+str(l)])
   v=(v@md['W2']+md['b2']).astype('f8');v=np.exp(v-v.max(1,keepdims=True));v/=v.sum(1,keepdims=True);out=[]
   for k in range(3):
    ed=(idx*7+k)%4;obs=z[idx,8*((k+1)%3),ed];w=v*md['L'][:,ed,obs].T;w/=w.sum(1,keepdims=True);p=(w@md['H'].reshape(len(md['H']),8)).reshape(-1,2,4);Y=B[:,k];got=p[idx[:,None],np.arange(2)[None,:],Y];acc=p.argmax(2)==Y;out.append(np.column_stack((-np.log(np.maximum(1e-30,got)).mean(1),acc.mean(1),p.max(2).mean(1),(p**2-2*p*np.eye(4)[Y]+np.eye(4)[Y]).sum(2).mean(1))))
   mean=np.mean(out,axis=0);rec.append(dict(rep=r['rep'],minutes=r['limit']//60,train=mean[tr].mean(0).tolist(),dev=mean[~tr].mean(0).tolist()))
 wr(HOME/'training_diagnosis.json',dict(columns=['paired_scope_logloss','top1_accuracy','confidence_in_mode','brier'],train=int(tr.sum()),dev=int((~tr).sum()),results=rec,split='three disjoint 8-tape blocks, separate actual receipt with fixed action for every checkpoint, both scope axes, one row per numeric root; not used for selection'))
if __name__=='__main__':main()

