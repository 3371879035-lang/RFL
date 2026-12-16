from world455 import *
from learn455 import embedding
@torch.inference_mode()
def play(nets,cs,order,log):
    z={k:v[None] for k,v in public(cs,order).items()};main,ordinary=nets;use=[0,1,2,3,4,5,6,7,10];L=len(use)
    aa=np.tile(use,3);bb=np.repeat(BUDGETS,L);ix=np.zeros(len(aa),int);e=Env(z,ix,bb,aa,Live(cs),log)
    em=embedding(main,z,ix);em2=embedding(ordinary,z,ix);assert np.all(e.b>=0)
    for tick in range(T*2):
        t,post=divmod(tick,2);st=e.state(tick);cur,mem,attr,can=st
        vals,sy,_,_=scores(main,em,st);sy=sy.softmax(-1).numpy()
        j=np.flatnonzero(aa==10);s2=tuple(v[j] for v in st);v2,sy2,*_=scores(ordinary,em2[j],s2);vals[j]=v2;sy[j]=sy2.softmax(-1).numpy()
        ac=vals.argmax(1);comp=np.flatnonzero(aa==0)
        # Matched decisions at the autonomous trajectory's exact history, money and purchased information.
        cv=(cur[comp],e.curmem[comp],attr[comp],can[comp]);nv,*_=scores(main,em[comp],cv)
        dm=mem[comp].copy();newq=e.track[comp,t,0]-K-1
        if post:
            k=np.flatnonzero(newq>=0)
            dm[k,cur[comp[k]],newq[k],e.obs[comp[k],t]]-=1
        nv2,*_=scores(main,em[comp],(cur[comp],dm,attr[comp],can[comp]))
        e.diag[comp,t,post]=np.stack([ac[comp],nv.argmax(1),nv2.argmax(1),can[comp].sum(1)-1],1)
        j=np.flatnonzero(np.isin(aa,[6,7]))
        if t==0:ac[j]=0 if post else K+1+vals[j,K+1:].argmax(1)
        if not post:e.probs[:,t]=sy;e.predr[:,t]=np.stack([vals[:,1:K+1],vals[:,K+1:]],-1)
        log('choice',[tick,ac,e.b.copy()]);e.advance(tick,ac,can)
    def shapes(*extra,dtype='i2',fill=-1):return np.full((3,len(ARMS),*extra),fill,dtype)
    deps=shapes(T);spent=shapes(T);track=shapes(T,2);obs=shapes(T);g=shapes(T,fill=0);diag=shapes(T,2,4);pr=shapes(T,K,S,dtype='f4',fill=0)
    for i,(bu,ar) in enumerate(zip(bb,aa)):
        j=BUDGETS.index(bu);deps[j,ar]=[cs[d].ids[n] if n>=0 else cs[d].F for n,d in zip(e.deps[i],order)]
        spent[j,ar]=e.cost[i];track[j,ar]=e.track[i];obs[j,ar]=e.obs[i];g[j,ar]=e.gs[i];diag[j,ar]=e.diag[i];pr[j,ar]=e.probs[i]
    for j,bu in enumerate(BUDGETS):
        for ar in [8,9]:
            bank=int(bu-z['spent'].sum());held=[q.F for q in cs]
            for t,c in enumerate(order):
                if t<3:
                    log('legacy_request',[j,ARMS[ar],t,int(c),bank])
                    dep,fee,hist=cs[c].legacy_once(ARMS[ar],bank);assert fee<=bank;bank-=fee;held[c]=dep
                    log('legacy_receipt',[j,ARMS[ar],t,int(c),dep,fee,bank,hist])
                deps[j,ar,t]=held[c];spent[j,ar,t]=bu-bank
        # Sealed feedback first becomes available on the return to A and at no new fee.
        ret=int(np.flatnonzero(order[3:]==0)[0])+3
        for arr in (track,spent,deps):assert np.array_equal(arr[j,6,:ret],arr[j,7,:ret])
        assert np.array_equal(obs[j,6,:ret],obs[j,7,:ret])
    log('decisions_closed',[deps,spent,track,obs,g])
    ys=np.empty((3,len(ARMS),T,32),'i1')
    for t,c in enumerate(order):
        for a in np.unique(deps[:,:,t]):
            yy=cs[c].future(int(t>=3),int(a),True);ys[:,:,t][deps[:,:,t]==a]=yy
    expected=np.zeros((3,2),'f4');news=np.zeros(3,'i2')
    for j in range(3):
        q=int(track[j,6,0,0])-K-1;actual=cs[0].observe('next',1,cs[0].ids[q])[0];news[j]=actual
        expected[j]=[pr[j,ar,ret,q,actual] for ar in (6,7)]
    return dict(roots=z['roots'][0],order=order,kind=z['kind'][0],F=z['F'][0],ids=z['ids'][0],prefix=z['spent'][0],
                deps=deps,cost=spent,action=track,obs=obs,gate=g,diag=diag,forecasts=pr,masked_pair=expected,ret_obs=news,Y=ys)
