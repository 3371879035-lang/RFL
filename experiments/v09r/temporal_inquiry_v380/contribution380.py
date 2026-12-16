"""Stored matched contrasts, never choose a policy by blind outcomes.
Fixed before reading repaired evaluation. Reconstruct the final learner and the
same estimator without only its last batch of genuinely purchased receipts.
Earlier purchases, contexts, tie draws, and evaluation alternatives stay fixed.
"""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from run380_wirefix import Investigator,np,K,AR,E,read,save
def npz(p):
    with np.load(p) as f:return dict(f)
def fav(p,tie):
    return np.where(p[:,1]>p[:,0],1,np.where(p[:,1]<p[:,0],0,tie))
def contrast(b,a,hit):
    ii=np.arange(len(b));bb=hit[ii,b];aa=hit[ii,a]
    return Counter(n=len(b),switched=int((b!=a).sum()),gained=int((~bb&aa).sum()),lost=int((bb&~aa).sum()),net=int(aa.sum())-int(bb.sum()))
def one(arg):
    r,i=arg;w=r/str(i);cfg=read(r/'start.json')['cfg'];cnt=defaultdict(Counter);mx=0.;overlap=Counter()
    pre={}
    for k in K:
        for ar in AR:
            t=k+'_';data=[[] for _ in range(4)]
            for j in range(cfg['waves']):
                d=w/f'{j:02}_practice';q=npz(d/'inquiries_before_alternative.npz');obs=npz(d/'observed.npz')
                c=q[t+'c_'+ar+'_buy'];y=obs[t+'hit'][np.arange(len(c)),c].astype(float);ww=1/q[t+ar+'_prop']
                for dest,arr in zip(data,(q[t+'history'],c,ww,y)):dest.append(arr)
            def estimate(end):
                m=Investigator();m.add(*(np.concatenate(a[:end]) for a in data));return m
            pre[k,ar]=estimate(-1),estimate(None)
    for j in range(cfg['blind_panels']):
        d=w/f'{j:02}_blind';q=npz(d/'inquiries_before_alternative.npz');obs=npz(d/'observed.npz');e=npz(d/'early.npz')
        with np.load(d/'before.npz') as f:ids=f['root']
        uu,tt=(set(ids[q[k+'_selected']].tolist()) for k in K);overlap.update(U=len(uu),T=len(tt),shared=len(uu&tt),union=len(uu|tt))
        for k in K:
            t=k+'_';hit=obs[t+'hit'];x=q[t+'history'];tie=e['tie'][q[t+'selected']]
            for ar in AR:
                prior,after=pre[k,ar];old=fav(prior.forecast(x),tie);raw=after.forecast(x);err=float(np.max(np.abs(raw-q[t+ar+'_p']))) if len(x) else 0.;mx=max(mx,err);assert err<1e-10
                new=fav(raw,tie);const=q[t+'c_'+ar+'_constant'];kept=q[t+'c_'+ar]
                assert np.array_equal(new,q[t+'c_'+ar+'_candidate'])
                for label,b,a in [('last_receipts_to_candidate',old,new),('constant_to_candidate',const,new),('constant_to_used',const,kept)]:
                    cnt[k+'/'+ar+'/'+label].update(contrast(b,a,hit))
    return i,cnt,overlap,mx
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);r=E/ap.parse_args().root;cfg=read(r/'start.json')['cfg']
    assert (r/'report'/'summary.json').is_file()
    with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as p:res=list(p.map(one,[(r,i) for i in cfg['sources']]))
    cnt=defaultdict(Counter);ov=Counter();raw={};mx=0.
    for i,cc,o,m in res:
        for k,v in cc.items():cnt[k].update(v)
        raw[str(i)]=dict(cc);ov.update(o);mx=max(mx,m)
    save(r/'report'/'contribution.json',dict(counts=dict(cnt),distinct_selected_ordinary_roots=dict(ov),max_frozen_reconstruction_error=mx,by_source=raw))
if __name__=='__main__':main()
