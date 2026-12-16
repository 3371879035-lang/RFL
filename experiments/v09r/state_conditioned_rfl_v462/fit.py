from world import *
from itertools import product
from collections import defaultdict
EDGE=.0625
def sign(d):return 0 if d< -EDGE else 2 if d>EDGE else 1
def token(rc):
    d=value({'bit':rc['candidate']})-value({'bit':rc['original']})
    h=rc['hits'];w=rc['window_delta']
    return (int(np.sign(d))+1)*12+min(h,2)*4+(0 if w is None else 1 if w[0]<0 else 2 if w[0]<3 else 3)
def grammar():
    X=np.array([x for root in roots('train') for t in range(3) for x in rr(world(root,'1',t),root)['state']])
    bins=[]
    for j in range(8):
        if j in (0,2,3,5,6):
            pts=sorted(set(map(int,np.quantile(X[:,j],[1/3,2/3],method='inverted_cdf'))))
            bins.append(list(zip([-10**9,*[p+1 for p in pts]],[*pts,10**9])))
        else:bins.append([(int(x),int(x)) for x in np.unique(X[:,j])])
    return bins,[(a,j,l,h,b) for j,row in enumerate(bins) for l,h in row for a,b in product(range(4),repeat=2) if a!=b]
def grades(split,rules,n):
    # All tested rules independently run to termination. Common base on identical episode.
    stats=np.zeros((len(rules),8),dtype=np.int64);g=np.zeros((len(rules),len(roots(split)),3))
    for i,root in enumerate(roots(split)):
        for k,enc in enumerate(('1','A','B')):
            for t in range(n):
                s=world(root,enc,200+t);L=rr(s,root)
                for j,rule in enumerate(rules):
                    R=rr(s,root,rule);z=receipt(L,R);dy=value(R)-value(L)
                    stats[j]+=[1,z['hits']>=2,z['hits'],z['candidate_frames'],z['divergence'],z['common_frames'],z['unmatched_frames'],int(2*dy)]
                    g[j,i,k]+=dy/n
    return stats,g
def fit():
    bins,rules=grammar()
    data,g=grades('trigger_cal',rules,2)
    keep=[j for j,z in enumerate(data) if 2*z[1]>=z[0]]
    assert keep
    rs=[rules[j] for j in keep]
    _,gt=grades('train',rs,4)
    # E[min-regret of the best fixed action]: both signs must actually matter.
    merits=np.minimum(np.maximum(gt,0).mean(axis=(1,2)),np.maximum(-gt,0).mean(axis=(1,2)))
    selected=int(np.argmax(merits));rule=rs[selected]
    st,gc=grades('calibration',rs,6)
    fix=int(np.argmax(np.r_[0,gc.mean((1,2))]))-1
    fixed=rs[fix] if fix>=0 else None
    # Classes estimated by paired native utility on train only; receipt tapes are disjoint.
    count=np.zeros((2,3,36));freq=np.zeros(3);training=[]
    for root in roots('train'):
        for enc in ('1','A','B'):
            ds=[value(R)-value(L) for L,R in (pair(root,enc,t,0,rule) for t in range(400,424))]
            cl=sign(np.mean(ds));freq[cl]+=1
            sy=[[] for _ in range(2)]
            for q in (0,1):
                for t in range(12):
                    z=token(receipt(*pair(root,enc,500+t,q,rule)));count[q,cl,z]+=1;sy[q].append(z)
            training.append(dict(root=root,enc=enc,dy=ds,hyp=cl,tokens=sy))
    # Hierarchical smoothing to unconditional receipt frequency, two pseudo-episodes/class.
    lk=count.copy()
    for q in (0,1):
        marginal=(count[q].sum(0)+1)/(count[q].sum()+36)
        lk[q]=(count[q]+2*marginal)/(count[q].sum(1)[:,None]+2)
    model=dict(rule=rule,fixed=fixed,prior=(freq+1)/(freq.sum()+3),lk=lk)
    dump('model.json',model)
    dump('fit.json',dict(bins=bins,rule_fields=['request','j0','inclusive_min','inclusive_max','replacement'],rules=rules,
        stat_fields=['episodes','episodes_hits_ge2','hits','candidate_frames','different_common_actions','common_frames','unmatched_tail_frames','sum_twice_utility_difference'],
        filter_stats=data,kept_indices=keep,train_merits=merits,selected_index=keep[selected],calibration_stats=st,calibration_root_deltas=gc,
        class_counts=freq,likelihood_counts=count,training=training,
        fixed_index=keep[fix] if fix>=0 else None))
if __name__=='__main__':fit()

