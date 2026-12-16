"""On sealed held roots: signal-matched versus independent alternatives and random partitions."""
import numpy as np
from collections import Counter
def role_counts(y,act,anc,paid,eligible):
    row=np.arange(len(y));u=y[row,act];a=y[row,anc];diff=u-a
    assert (u>=-1).all() and (a>=-1).all()
    return Counter(raw=int(u.sum()),raw_gain=int((u>0).sum()),raw_harm=int((u<0).sum()),base=int(a.sum()),delta=int(diff.sum()),better=int((diff>0).sum()),worse=int((diff<0).sum()),reads=int(paid.sum()),ticks=int(40*diff.sum()-paid.sum()),program_changed=int((act!=anc).sum()),eligible=int(eligible.sum()),n=len(y))
def notice_detail(s,ids,ms,y,acts,query):
    i=np.arange(len(ids));ys=y[ids];sy=ms[ids]-3;assert ((ys>=-1)&(ys<=1)).all() and ((sy>=0)&(sy<5)).all()
    ps=s['ps'][ids];qs=s['q'][ids];bar=s['bar'][ids];c=s['cs'][ids];c0=s['c0'][ids];free=s['free'][ids]
    true=c[i,sy];fake=c[i,s['fake_symbol'][ids]];row=ys[i,true];un=ys[i,c0];fr=ys[i,free];avg=(ps*ys[i[:,None],c]).sum(1);base=Counter(n=len(i),true_minus_noread=int((row-un).sum()),true_minus_imagined_draw=int((row-ys[i,fake]).sum()),true_minus_expected_imagined=float((row-avg).sum()),true_minus_free=int((row-fr).sum()),possible_switch=int(np.any(c!=c0[:,None],axis=1).sum()),actually_switch=int((true!=c0).sum()))
    # Fixed two alternatives, not just the actions a policy happens to choose.
    for tag,p in [('real',qs[i,sy]),('imag',qs[i,s['fake_symbol'][ids]]),('bar',bar)]:
        base[tag+'_se']=float(((p[:,1:]-ys[:,1:])**2).sum())
    examples=[]
    for a in ('active','random'):
        q=query[a][ids];d=ys[i,acts[a][ids]]-fr
        assert np.array_equal(d,np.where(q,row-fr,0));exs=np.flatnonzero(q&(d!=0))
        base.update({a+'_read':int(q.sum()),a+'_sw':int((q&(true!=free)).sum()),a+'_up':int((d>0).sum()),a+'_down':int((d<0).sum()),a+'_true_minus_free':int(d.sum()),a+'_matched_excess':float(((row-avg)*q).sum()),a+'_predicted_excess_free':float(s['value'][ids][q].sum())})
        if a=='active':
            for j in [*exs[d[exs]>0][:1],*exs[d[exs]<0][:1]]:
                examples.append(dict(l=int(ids[j]),answer=int(sy[j]+3),no_read=int(free[j]),with_read=int(true[j]),y=ys[j].tolist(),pred_net=float(s['value'][ids[j]]-.025)))
    return base,examples
def split_check(records,seed,draws=128):
    rng=np.random.default_rng(seed);groups={}
    for key,s,y in records:groups.setdefault(key,[]).append((s,y))
    n=len(records);lo=hi=match=shared=inform=0;null=np.zeros(draws,int)
    for items in groups.values():
        ss=np.asarray([s for s,y in items]);ys=np.asarray([y for s,y in items]);v=ys.sum(0).max();h=ys.max(1).sum();lo+=int(v);hi+=int(h)
        if len(items)>1:shared+=len(items)
        if h==v or np.unique(ss).size<2:continue
        inform+=1;u=np.unique(ss);z=np.stack([ys[ss==s].sum(0) for s in u]).max(1).sum()-v;match+=int(z)
        # Shuffle legitimate symbols among these indistinguishable cases, preserving their counts.
        for t in range(draws):
            perm=rng.permutation(ss);null[t]+=int(sum(max(ys[perm==s].sum(0)) for s in u)-v)
    return dict(n=n,keys=len(groups),repeated_cases=shared,potential_cells=inform,public_bound=lo,per_case_ceiling=hi,true_split_increment=match,null=null.tolist())
