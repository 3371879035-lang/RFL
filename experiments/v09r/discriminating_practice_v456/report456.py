"""Frozen-field accounting. Acquired native receipts are scored separately from future ordinary use."""
from study456 import *
import json,argparse
def join(out,phase):
    zz=[];groups=[]
    for d in sorted(out.glob(phase+'_[0-9][0-9][0-9]')):
        meta=p.rd(d/'manifest.json')['shards'];z=data(d,meta)
        for m in meta:groups.extend([f'{d.name}:{m["i"]}']*m['rows'])
        if z:zz.append(z)
    return cat(zz),np.array(groups)
def signlabel(x):
    h=x.sum(-1);return (1+np.sign(h[:,R]-h[:,L])).astype(int)
def bounds(v,g):
    if not len(v):return None
    blocks,ix=np.unique(g,return_inverse=True)
    sz=np.bincount(ix);sm=np.bincount(ix,weights=v)
    sam=np.random.default_rng(45631).integers(len(sz),size=(4000,len(sz)))
    lo,hi=np.quantile(sm[sam].sum(1)/sz[sam].sum(1),[.025,.975])
    return [float(x) for x in (np.mean(v),lo,hi)]
def extract(z,bi,arm):return dict(zip(KEY,z['acts'][:,bi,ARMS.index(arm)].T))
def payoff(z,a):
    ii=np.arange(len(z['roots']));av=z['yb'][ii,a['deployed']].mean(-1);bv=z['by'].mean(-1)*(a['Bdeployed']!=0)
    return av,bv,500*(av+bv)
def claims(z,a,sel):
    ii=np.flatnonzero(sel);d=a['d'][ii];q=a['q'][ii];tok=a['symbol'][ii];true=signlabel(z['hb'])[ii,d]
    pr=z['prior'][ii,d].astype(float);lik=z['lik'][ii,d,:,q].astype(float);marg=z['marg'][ii,q]
    mx=(pr[:,:,None]*lik).sum(1);sl=np.arange(len(ii));evi=lik[sl,:,tok];post=pr*evi;post/=post.sum(1,keepdims=True)
    y1=signlabel(z['yb'])[ii,d];n0=np.log(pr[sl,true]);n1=np.log(post[sl,true]);ll=np.log(lik[sl,true,tok])-np.log(mx[sl,tok])
    return ii,dict(truth=true,post=post,pri=pr,lik=lik,tok=tok,q=q,d=d,mix=mx,evi=evi,read_minus_prior=n1-n0,
        priorloss=-n0,postloss=-n1,brier_prior=((pr-np.eye(3)[true])**2).sum(1),brier_post=((post-np.eye(3)[true])**2).sum(1),
        true_future_agrees=y1==true,conditioned_loglift=ll,uncond_log=-np.log(marg[sl,tok]),mix_log=-np.log(mx[sl,tok]),
        priorright=pr.argmax(1)==true,postright=post.argmax(1)==true,changedmode=post.argmax(1)!=pr.argmax(1))
def score(out):
    z,g=join(out,'field');n=len(g);ii=np.arange(n);sw=z['switch']
    comparisons={};summ={};evidence={};examples=[]
    for bi,budget in enumerate(BUD):
        sums={};diff={};evs={}
        for name in ARMS:
            a=extract(z,bi,name);av,bv,v=payoff(z,a)
            # Independent readback of each charged trial and deployment against the native assay arrays.
            q=a['q'];asked=q>=0;idx=np.flatnonzero(asked)
            assert np.array_equal(a['symbol'][idx],z['z'][idx,0,q[idx]]) and np.array_equal(a['fee'][idx],z['qfee'][idx,0,q[idx]])
            sent=a['sent'];gate=z['vd'][ii,sent].sum(-1)>0;bd=(z['bv'].sum(-1)>0)&(a['Bsent']==1)
            assert np.array_equal(a['deployed'],np.where(gate,sent,0)) and np.array_equal(a['Bdeployed'],2*bd)
            assert np.array_equal(a['used'],z['prefix']+a['fee']+z['vfee'][ii,sent].sum(-1)+a['Bsent']*z['bc'].sum(-1))
            assert (a['used']<=budget).all()
            sums[name]=dict(asked=int(asked.sum()),candidate_v_candidate=int((q>=3).sum()),post_nom_change=int((asked&(a['pre']!=a['nom'])).sum()),
                A_verified=int((sent!=0).sum()),A_deployed=int((a['deployed']!=0).sum()),A_better=int((av>0).sum()),A_worse=int((av<0).sum()),
                B_verified=int(a['Bsent'].sum()),B_deployed=int(bd.sum()),paid_mean=float(a['used'].mean()),
                A_per1000=float(1000*av.mean()),B_per1000=float(1000*bv.mean()),both_per1000=bounds(v,g),
                by_regime_per1000=[float(v[sw==k].mean()) for k in (0,1)])
            if name in ('self','force_read','ordinary_force_read','entropy_read') and len(idx):
                ids,cl=claims(z,a,asked)
                evs[name]=dict(n=len(ids),independent_streams=len(np.unique(z['roots'][ids,0])),truth_counts=np.bincount(cl['truth'],minlength=3).tolist(),
                    priorloss=float(cl['priorloss'].mean()),postloss=float(cl['postloss'].mean()),loglift_nats=bounds(cl['read_minus_prior'],g[ids]),
                    positive=int((cl['read_minus_prior']>0).sum()),negative=int((cl['read_minus_prior']<0).sum()),
                    brier=[float(cl[k].mean()) for k in ('brier_prior','brier_post')],
                    top1=[int(cl[k].sum()) for k in ('priorright','postright','changedmode')],replicate_sign_agreement=float(cl['true_future_agrees'].mean()),
                    compared_to_marginal=[float(cl[k].mean()) for k in ('mix_log','uncond_log')],argmax_process_correct=int((cl['mix'].argmax(1)==cl['tok']).sum()),
                    prior_argmax_predicted=[float(v) for v in cl['pri'].mean(0)],
                    by_regime_nats={str(w):bounds(cl['read_minus_prior'][sw[ids]==w],g[ids][sw[ids]==w]) for w in (0,1)},
                    strata={str(w):dict(n=int((cl['truth']==w).sum()),mean=float(cl['read_minus_prior'][cl['truth']==w].mean()) if (cl['truth']==w).any() else None) for w in (0,1,2)})
        for left,right in [('self','same_fee_unread'),('self','ordinary_fit'),('self','ordinary_shared'),('self','direct'),('self','old_direct'),
                         ('self','entropy_read'),('force_read','force_unread'),('ordinary_force_read','ordinary_force_unread'),('ordinary_force_read','copy_old'),
                         ('force_read','ordinary_force_read'),('self','hold_A')]:
            a,b=extract(z,bi,left),extract(z,bi,right);av,bv,v=payoff(z,a);av0,bv0,v0=payoff(z,b)
            if (left,right) in [('self','same_fee_unread'),('force_read','force_unread'),('ordinary_force_read','ordinary_force_unread'),('ordinary_force_read','copy_old')]:
                for k in ('d','q','fee','symbol','pre'):assert np.array_equal(a[k],b[k]),(left,right,k)
            delta=v-v0;change=a['nom']!=b['nom'];dep=a['deployed']!=b['deployed']
            diff[left+' - '+right]=dict(delta_per1000=bounds(delta,g),by_regime_per1000=[bounds(delta[sw==k],g[sw==k]) for k in (0,1)],
                steps=bounds((a['used']-b['used']).astype(float),g),nominations=int(change.sum()),deploy_diff_A=int(dep.sum()),
                deploy_diff_B=int((a['Bdeployed']!=b['Bdeployed']).sum()),
                better_same_worse=list(map(int,[(delta>0).sum(),(delta==0).sum(),(delta<0).sum()])),
                changed_A_better_worse_flat=list(map(int,[((av>av0)&dep).sum(),((av<av0)&dep).sum(),((av==av0)&dep).sum()])))
        if budget==504:
            # For interpretability choose first improved/worse/no-action-changed example, not best effect.
            for left,right in [('self','same_fee_unread'),('force_read','force_unread')]:
                a,b=extract(z,bi,left),extract(z,bi,right);sel=a['q']>=0;id0,cl=claims(z,a,sel);av,bv,v=payoff(z,a);av0,bv0,v0=payoff(z,b)
                for cat,mask in [('better',v>v0),('worse',v<v0),('changed_but_tie',(v==v0)&(a['nom']!=b['nom'])),('no_change',a['nom']==b['nom'])]:
                    loc=np.flatnonzero(mask[id0])
                    if not len(loc):continue
                    j=int(loc[0]);i=int(id0[j]);tok=int(cl['tok'][j]);li=cl['lik'][j]
                    examples.append(dict(contrast=left+' - '+right,kind=cat,roots=z['roots'][i].tolist(),regime=int(sw[i]),d=Q[a['d'][i]],q=Q[a['q'][i]],receipt=tok,
                        expected_token_given_each_claim=li.argmax(1).tolist(),p_actual_given_claim=li[:,tok].tolist(),prior=cl['pri'][j].tolist(),posterior=cl['post'][j].tolist(),
                        practice_sign=int(cl['truth'][j])-1,pre=int(b['nom'][i]),post=int(a['nom'][i]),deployed=[int(a['deployed'][i]),int(b['deployed'][i])],
                        verify_A=z['vd'][i,a['sent'][i]].tolist(),A_future32_sum=[int(z['yb'][i,a['deployed'][i]].sum()),int(z['yb'][i,b['deployed'][i]].sum())],
                        B_sent=[int(a['Bsent'][i]),int(b['Bsent'][i])],ordinary_difference_per1000=float(v[i]-v0[i])))
        summ[str(budget)]=sums;comparisons[str(budget)]=diff;evidence[str(budget)]=evs
    # Hard repeat sanity specifically on its legal F-vs-ordinary question.
    tok=z['z'][:,0,0];old=z['obs'][:,0];mask=tok!=old
    repeat={'same':int((~mask).sum()),'n':n,'by_regime':[[int(((~mask)&(sw==j)).sum()),int((sw==j).sum())] for j in (0,1)]}
    outj=dict(rows=n,streams=len(np.unique(z['roots'][:,0])),clusters=len(np.unique(g)),checkpoint=p.rd(out/'status.json')['checkpoints'],
             arms=ARMS,budgets=BUD,metrics=summ,paired=comparisons,claims=evidence,example=examples,copy_old=repeat,
             training=p.rd(out/'train_done.json'),field=p.rd(out/'field_done.json'))
    p.wr(out/'results.json',outj)
    print(p.enc(dict(rows=n,streams=outj['streams'],main=summ['504'],contrasts=comparisons['504'],claims=evidence['504'])),flush=True)
if __name__=='__main__':
    import sys
    score(Path(sys.argv[1]).resolve())
