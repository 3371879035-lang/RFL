from env435 import HOME,rd,wr,digest,DECODE
from analyze435 import log
import numpy as np,gzip,json
def main():
 o=HOME/'field';fq=rd(HOME/'historical_frequency.json');f=HOME/'historical_frequency.npz';assert digest(f)==fq['sha'];tb=np.load(f);conditional=tb['conditional'];baseline=tb['baseline'];rows=[];eg=None
 for w in rd(o/'audit.json')['workers']:
  with gzip.open(o/f"verified_{w['i']}.json.gz",'rb') as fp:
   for r in json.load(fp):
    cc=np.array(r['C']);z=np.array(r['Z']);y=DECODE[cc];same=cc[:,2]==4;sing=(cc[:,:2]!=4).any(1);nonadd=(y[:,2]-y[:,0]-y[:,1]!=0).any(1);tt=r['ticket'];d=tt['chosen'];h=(z.reshape(4,8,2,2)//12!=4).any(1)@np.array([1,2]);hs=h[:,d//2];obs=r['z'][str(d)];end,m=divmod(obs,12);P=np.array(tt['hypotheses'][d]['joint_given_h']).reshape(4,9,12)
    learned=log(P[hs,end,m])-log(P[hs,end,:].sum(1));fqscore=log(conditional[d,hs,end,m]);base=log(baseline[d,end,m]);rows.append((r['root'],int((same&sing).any()),int(same.all() and sing.any()),int(nonadd.any()),(same&sing).sum(),nonadd.sum(),float((fqscore-base).mean()),float((fqscore-learned).mean())))
    if same.all() and sing.any() and (eg is None or r['root']<eg['root']):
     ix=int(np.flatnonzero(sing)[0]);eg=dict(root=r['root'],source=r['i'],track=r['k'],rules=r['rules'],t=24+ix,delta=DECODE[cc[ix]].tolist(),underlying=DECODE[cc].sum(0).tolist(),question=int(d),observed=obs)
 roots,iv,nc=np.unique([r[0] for r in rows],return_inverse=True,return_counts=True);ix=np.random.default_rng(435501).integers(len(nc),size=(3000,len(nc)))
 def ci(j):
  a=np.bincount(iv,weights=[r[j] for r in rows])/nc;return [float(a.mean()),*map(float,np.quantile(a[ix].mean(1),[.025,.975]))]
 wr(HOME/'evidence_result.json',dict(cases=len(rows),roots=len(roots),any_cancel=sum(int(r[1]) for r in rows),all_cancel=sum(int(r[2]) for r in rows),interaction_cases=sum(int(r[3]) for r in rows),cancel_tapes=sum(int(r[4]) for r in rows),nonadd_tapes=sum(int(r[5]) for r in rows),total_tapes=32*len(rows),freq_process_gain_over_marginal=ci(6),freq_process_gain_over_network=ci(7),all_cancel_example=eg,train_reference=fq))
if __name__=='__main__':main()

