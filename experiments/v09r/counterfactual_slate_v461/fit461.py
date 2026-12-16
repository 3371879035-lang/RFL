"""Learn outcome-conditional likelihood ratios only on real earlier training branches; no blind data."""
from base461 import *
def fit():
    tbl=np.zeros((5,3,NZ));real=Counter();roots=set();ntr=0;manifest=[]
    for index in sorted(TRAIN.glob('w_*/index.json')):
        for it in p.rd(index):
            f=index.parent/it['file'];assert p.dig(f)==it['sha'];manifest.append([str(f.relative_to(TRAIN)),it['sha']])
            if not it['rows']:continue
            with np.load(f) as a:z={k:a[k] for k in ('source','roots','x','probe','checks','future')}
            for i in range(0,len(z['roots']),2):
                root=int(z['roots'][i,0]);assert root not in roots and np.array_equal(z['roots'][i],z['roots'][i+1]);roots.add(root)
                cnt=np.zeros_like(tbl);seen=set();ids={};out={}
                for j in (i,i+1):
                    assert z['source'][j]==j-i
                    pp=[ids.setdefault(xx.tobytes(),len(ids)+1) for xx in z['x'][j]]
                    for h,pg in enumerate(pp):
                        val=int(z['future'][j,h].sum()) if int(z['checks'][j,h].sum())>0 else 0
                        row=(val,tuple(map(int,z['probe'][j,:,h])));assert pg not in out or out[pg]==row;out[pg]=row
                    for leader in pp:
                        for comp in [0]+pp:
                            if comp==leader:continue
                            k=int(np.sign((out[comp][0] if comp else 0)-out[leader][0]))+1
                            for q in pp:
                                key=(leader,comp,q)
                                if key in seen:continue
                                seen.add(key);r=(3 if q==leader else 4) if comp==0 else (0 if q==leader else 1 if q==comp else 2)
                                for symbol in out[q][1]:cnt[r,k,symbol]+=1
                ntr+=len(seen);mass=cnt.sum((1,2));assert np.all(mass>0);tbl+=cnt/mass[:,None,None]
    marg=(tbl.sum(1)+.5);marg/=marg.sum(1,keepdims=True);conditional=tbl+marg[:,None,:];conditional/=conditional.sum(2,keepdims=True)
    prior=tbl.sum(-1)+1;prior/=prior.sum(1,keepdims=True)
    assert len(roots)==p.rd(TRAIN/'training.json')['streams'] and p.dig(WEIGHTS)==SHA
    p.wr(ROOT461/'training_likelihood.json',dict(roots=len(roots),unique_ordered_program_triplets_within_roots=ntr,roles=ROLES,
       labels=['leader_better','equal','challenger_better'],ratio=conditional/marg[:,None,:],prior=prior,weighted_counts=tbl,train_shard_manifest_sha256=hashlib.sha256(p.enc(manifest).encode()).hexdigest(),weights=SHA))
if __name__=='__main__':fit()
