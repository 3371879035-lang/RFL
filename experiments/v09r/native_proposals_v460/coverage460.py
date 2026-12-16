"""Descriptive paired training archive: how many *different tasks* get a good offer? No new simulator calls."""
from pathlib import Path
import json,sys,numpy as np
def read(train,dst):
    keys='source explore checks future probe ph roots'.split();st={k:[] for k in keys}
    for f in sorted(train.glob('w_*/data_*.npz')):
        with np.load(f) as z:
            if not z.files:continue
            for k in keys:st[k].append(z[k])
    z={k:np.concatenate(v) for k,v in st.items()};assert (z['source'][::2]==0).all() and (z['source'][1::2]==1).all() and np.array_equal(z['roots'][::2],z['roots'][1::2])
    good=((z['checks'].sum(-1)>0)&(z['future'].sum(-1)>0)).sum(-1).reshape(-1,2)
    token=z['probe'].reshape(-1,2,3,3);rhs=z['ph'][:,:,:,1,:].reshape(-1,2,3,3,30)
    explor=z['explore'][::2];out={}
    for nm,select in [('both_proposal_methods',np.ones(len(good),bool)),('uniform_native_slate',explor==1),('previous_model_native_slate',explor==0)]:
        G=good[select];T=token[select];P=rhs[select];D={}
        for s,src in enumerate(('fixed','native')):
            count=G[:,s];t=T[:,s];p=P[:,s]
            D[src]=dict(useful_offers_per_root_counts=np.bincount(count,minlength=4).tolist(),useful_offers=int(count.sum()),covered_roots=int((count>0).sum()),
                identical_probe_token_for_all_three=float(np.all(t==t[:,:,:1],axis=2).mean()),
                identical_rhs_public_summary_all_three=float((np.max(np.abs(p-p[:,:,:1]),axis=(2,3))<1e-7).mean()))
        fix,aut=(G>0).T;D['matched']=dict(training_roots=len(G),both=int((fix&aut).sum()),only_fixed=int((fix&~aut).sum()),only_native=int((aut&~fix).sum()),neither=int((~aut&~fix).sum()))
        out[nm]=D
    with dst.open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
if __name__=='__main__':read(*[Path(a) for a in sys.argv[1:]])
