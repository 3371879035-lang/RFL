"""Outcome versus process information using a fixed already-purchased test and its authentic receipts."""
from report456 import *
def replay(out):
    z,g=join(out,'field');n=len(g);net=loadnet(out/'ck'/'self_final.pt');truth=signlabel(z['hb'])
    arms=['self','force_read','ordinary_force_read'];S={a:[] for a in arms};b=504
    act={a:extract(z,1,a) for a in arms}
    for i in range(n):
        pub={k:z[k][i] for k in ('x','h','bh','bx','cue','obs','prefix')}
        P=forecasts(net,pub);cash=b-int(pub['prefix'])
        for arm in arms:
            a=act[arm];d=int(a['d'][i]);q=int(a['q'][i])
            if q<0:continue
            zz=int(a['symbol'][i]);c=int(truth[i,d]);pr=P['pr'][d];lk=P['lik'][d,:,q];mix=P['mix'][d,q]
            groups=[np.ones(N,bool),np.arange(N)%5==zz%5,np.arange(N)//5==zz//5,np.arange(N)==zz]
            probs=[];noms=[];deps=[];trials=[];ys=[];Bs=[];bsent=[];used=[]
            for keep in groups:
                pp=pr*lk[:,keep].sum(1);pp/=pp.sum();probs.append(float(pp[c]))
                u=(mix[keep,None]*P['u'][d,q,keep]).sum(0)/mix[keep].sum()
                if keep.all():u=P['base']
                bal=cash-P['qc'][q];v=u+(bal-P['ac']>=168)*P['b']
                if bal<168:v[1:]=-1e8
                nominee=int(v.argmax());paid=int(a['fee'][i]);remaining=cash-paid;sent=nominee if remaining>=168 else 0
                adopt=sent if z['vd'][i,sent].sum()>0 else 0;remaining-=int(z['vfee'][i,sent].sum())
                bs=remaining>=168;bdep=2 if bs and z['bv'][i].sum()>0 else 0
                cost=b-remaining+(int(z['bc'][i].sum()) if bs else 0)
                val=500*(z['yb'][i,adopt].mean()+(z['by'][i].mean() if bdep else 0))
                noms.append(nominee);trials.append(sent);deps.append(adopt);ys.append(float(val));Bs.append(bdep);bsent.append(int(bs));used.append(cost)
            assert [noms[0],noms[3],trials[3],deps[3],Bs[3],used[3]]==[a[k][i] for k in ['pre','nom','sent','deployed','Bdeployed','used']]
            S[arm].append(dict(i=i,d=d,q=q,z=zz,truth=c,prob=probs,nom=noms,sent=trials,dep=deps,Bdep=Bs,y=ys,used=used))
    result={}
    for name,rs in S.items():
        if not rs:result[name]={};continue
        k={t:np.array([j[t] for j in rs]) for t in rs[0]};idx=k['i'];group=g[idx];res={}
        for label,mask in [('all',np.ones(len(idx),bool)),('actual_outcome_tied',k['z']%5==2),('actual_outcome_not_tied',k['z']%5!=2)]:
            if not mask.any():res[label]={'n':0};continue
            a={t:v[mask] for t,v in k.items()};pr=a['prob'];v=a['y'][:,3]-a['y'][:,1];extra=np.log(pr[:,3]/pr[:,1])
            res[label]=dict(n=sum(map(int,mask)),roots=len(np.unique(z['roots'][a['i'],0])),
                likelihood_loss_no_sign_process_both=(-np.log(pr).mean(0)).tolist(),extra_process_nats=bounds(extra,group[mask]),
                extra_signed_outcome_nats=bounds(np.log(pr[:,1]/pr[:,0]),group[mask]),
                nominated_diff=int((a['nom'][:,3]!=a['nom'][:,1]).sum()),A_adoption_diff=int((a['dep'][:,3]!=a['dep'][:,1]).sum()),
                B_adoption_diff=int((a['Bdep'][:,3]!=a['Bdep'][:,1]).sum()),paired_delta_per1000=bounds(v,group[mask]),
                actual_better_flat_worse=list(map(int,[(v>0).sum(),(v==0).sum(),(v<0).sum()])))
        result[name]=res
    p.wr(out/'process_only_readback.json',result);print(p.enc(result),flush=True)
if __name__=='__main__':
    import sys
    torch.set_num_threads(1);replay(Path(sys.argv[1]).resolve())
