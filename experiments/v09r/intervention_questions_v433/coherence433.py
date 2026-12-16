"""Secondary mathematical check, not a new actor or checkpoint choice: is the learned eight-trial ranking consistent with composing its one-trial law?"""
from learn433 import *
from collections import defaultdict
import gzip
def implied(t):
 # Differences -4,...,+4 on one paired perturbation, hence -32,...,+32 for eight.
 s=GRID[:,0]-GRID[:,1]+4;rows=[]
 for u in t:
  p=np.bincount(s,weights=u,minlength=9);q=np.ones(1)
  for _ in range(8):q=np.convolve(q,p)
  rows.append([q[33:].sum(),q[32],q[:32].sum()])
 return np.array(rows)
def main():
 ft=read(HERE/'fit'/'done.json');net=Deploy(HERE/'fit'/ft['selected']['file']);d8=implied(net.T);assert np.allclose(d8.sum(1),1);o=HERE/'live1';ans=defaultdict(list)
 for i in range(8):
  with gzip.open(o/f'verified_{i}.json.gz','rb') as f:rs=json.load(f)
  for r in rs:
   if r['sv']!=1:continue
   fd=o/'capture'/str(i)/f"window_{r['w']}_{r['k']}";e=next(a for a in read(fd/'prefix.json')['eligible'] if a['u']==r['u']);p=net.mix(np.array(e['x'],'f4'));z=5*(r['observed'][0]+2)+r['observed'][1]+2;w=p*net.T[:,z];w=w/w.sum()
   h=1-np.sign((np.diff(np.asarray(r['held'])[:,:,0],axis=1)[:,0]*(-1)).reshape(4,8).sum(1));h=h.astype(int);v=r['views']['choice'];m=v['read']['event'];w2=w*(net.L[:,z,v['j'],m] if m!=3 else 1);w2/=w2.sum()
   nll=lambda pr:-np.log(np.maximum(pr[h],1e-300)).mean()
   m0=w@d8;m1=w2@d8;direct=w2@net.D;assert np.allclose(direct,v['after'])
   ans[r['root']].append([nll(w@net.D),nll(direct),nll(m0),nll(m1),.5*abs(m1-direct).sum(),int(m1.argmax()!=direct.argmax())])
 vv=np.array([np.mean(rows,0) for rows in ans.values()]);mean=vv.mean(0)
 write(HERE/'coherence.json',dict(primary_roots=len(vv),free_rank_masked=mean[0],free_rank_choice=mean[1],iid_8_masked=mean[2],iid_8_choice=mean[3],read_gain_free=mean[0]-mean[1],read_gain_iid=mean[2]-mean[3],rank_distribution_TV=mean[4],modal_disagreement=mean[5],caution='conditional i.i.d. given a persistent latent context is a modeling hypothesis; no action was changed, no new interaction',code=sha(Path(__file__))))
if __name__=='__main__':main()
