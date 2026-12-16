from env465 import *
from itertools import product,combinations
from scipy.cluster.vq import kmeans2
def grammar():
    X=np.array([x for r in roots('grammar') for t in range(3) for x in roll(r,0,10+t,schedule(r,'s')[0])['state']])
    bs=[]
    for j in range(8):
        if j in (0,2,3,5,6):
            p=sorted(set(map(int,np.quantile(X[:,j],[1/3,2/3],method='inverted_cdf'))));b=list(zip([-10**9,*[x+1 for x in p]],[*p,10**9]))
        else:b=[(int(x),int(x)) for x in np.unique(X[:,j])]
        bs.append(b)
    return [(a,j,l,h,b) for j,B in enumerate(bs) for l,h in B for a,b in product(range(4),repeat=2) if a!=b]
def bank(split,rules,nt):
    U=[];rep=np.zeros(len(rules),int);n=0
    for r in roots(split):
        for e,law in enumerate(schedule(r,'s',2)):
            ys=[]
            for t in range(nt):
                s=spec(r,e,200+t,law);vv=[w.rr(s,r,k) for k in rules]
                ys.append([w.value(v) for v in vv]);rep+=np.array([len(v['hits'])>=2 for v in vv]);n+=1
            U.append(np.mean(ys,0))
    return np.array(U),rep,n
def library():
    rs=grammar();_,rep,n=bank('screen',rs,2);ids=np.where(2*rep>=n)[0];legal=[None]+[rs[i] for i in ids]
    vs,_,_=bank('select',legal,8);fixed=int(np.argmax(vs.mean(0)));cv,_,_=bank('cover',legal,8)
    chosen=list(dict.fromkeys([0,fixed]));history=[]
    while len(chosen)<5:
        best=cv[:,chosen].max(1)
        delta=np.maximum(0,cv-best[:,None]);gain=delta[:40].mean(0);gain[chosen]=-1
        j=int(np.argmax(gain));held=delta[40:,j].mean();history.append([j,gain[j],held])
        if gain[j]<=0 or held<=0:break
        chosen.append(j)
    assert len(chosen)>=3
    put('library.json',dict(grammar=rs,repeat=rep,n=n,legal=legal,screen_indices=ids,
        select_utility=vs,cover_utility=cv,fixed_legal=fixed,chosen=chosen,margins=history))
    return [legal[j] for j in chosen],chosen.index(fixed)
def fit():
    rules,fixed=library();K=len(rules);Q=[(i,j,l) for i,j in combinations(range(K),2) for l in (0,1)]
    X=[];Y=[];P=[];O=[];states=[];ids=[]
    for r in roots('train'):
        laws=schedule(r,'s');states.append(laws)
        for e,law in enumerate(laws):
            x=context(obsrole(r,e,law,True,rules));X.append(x[:3]+x[3]);ids.append([r,e])
            def allruns(t,l):
                s=spec(r,e,t,law,l);return [w.rr(s,r,k) for k in rules]
            Y.append(np.mean([[w.value(v) for v in allruns(400+t,0)] for t in range(20)],0))
            cnt=np.zeros((len(Q),9));oc=np.zeros((K,4))
            for t in range(10):
                a=[allruns(500+t,l) for l in (0,1)]
                for q,(i,j,l) in enumerate(Q):cnt[q,symbol(a[l][i],a[l][j])['symbol']]+=1
                for i,v in enumerate(a[0]):oc[i,v['bit']]+=1
            P.append(cnt);O.append(oc)
    U=np.array(Y);D=U-U[:,:1]
    runs=[kmeans2(D[:,1:],6,iter=50,minit='++',seed=465+i) for i in range(12)]
    centers,Z=min(runs,key=lambda v:np.sum((D[:,1:]-v[0][v[1]])**2))
    # T is fit ONLY on true sequential neighbors; law values are not passed to this step.
    nextpairs=[[i,i+1] for i,(_,e) in enumerate(ids) if e<6];N=np.zeros((6,6))
    for i,j in nextpairs:N[Z[i],Z[j]]+=1
    put('model.json',dict(rules=rules,fixed=fixed,Q=Q,X=X,U=U,Z=Z,P=P,O=O,neighbors=nextpairs,T_counts=N,ids=ids))
    put('training_design.json',dict(rate=.225,streams=len(states),length=7,realized_switches=sum(a!=b for s in states for a,b in zip(s,s[1:])),transitions=len(nextpairs)))
if __name__=='__main__':fit()

