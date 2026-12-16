"""Unique stream pairing and results separated into prediction, inquiry, verification, deployment and later ordinary effect."""
from model455 import *
import json,sys
def read(out,phase):
    c={}
    for d in sorted(out.glob(phase+'_[0-9][0-9][0-9]')):
        for rec in p.rd(d/'manifest.json')['shards']:
            path=d/rec['file'];assert p.dig(path)==rec['data'] and p.dig(d/f"raw_{rec['i']}.jsonl.gz")==rec['raw']
            with np.load(path,allow_pickle=False) as z:
                for k in z:c.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(v) for k,v in c.items()}
def ci(v):
    v=np.asarray(v,'f8');rng=np.random.default_rng(SEED+19)
    if not len(v):return None
    res=np.concatenate([v[rng.integers(len(v),size=(100,len(v)))].mean(1) for k in range(40)])
    return [float(v.mean()),*map(float,np.quantile(res,[.025,.975]))]
def signs(x):return [int((x>0).sum()),int((x==0).sum()),int((x<0).sum())]
def panel_ci(x,block):
    u,j,n=np.unique(block,return_inverse=True,return_counts=True);s=np.bincount(j,weights=x)
    rng=np.random.default_rng(SEED+23);idx=rng.integers(len(n),size=(4000,len(n)));v=s[idx].sum(1)/n[idx].sum(1)
    return [float(np.mean(x)),*map(float,np.quantile(v,[.025,.975]))]
def report(out):
    z=read(out,'field');n=len(z['roots']);assert len(np.unique(z['roots']))==3*n
    sizes=[v['rows'] for d in sorted(out.glob('field_[0-9][0-9][0-9]')) for v in p.rd(d/'manifest.json')['shards']];block=np.repeat(np.arange(len(sizes)),sizes)
    dep=z['deps'];raw=z['Y'].mean(-1);res={};ii=np.arange(n);ord=z['order'];ret=3+(ord[:,3:]==0).argmax(1)
    f=z['F'][ii[:,None],ord]
    for ib,B in enumerate(BUDGETS):
        table={};couples={};V=raw[:,ib];R=V.mean(-1)
        for a,k in enumerate(ARMS):
            cost=z['cost'][:,ib,a];ap=z['action'][:,ib,a];dp=dep[:,ib,a];open_=np.ones((n,T),bool);gains=V[:,a]
            for t in range(3,6):open_[:,t]=dp[ii,ord[:,t]]==f[ii,ord[:,t]]
            accept=open_&(dp!=f);off=(cost[:, -1]>B)
            assert not off.any() and (np.diff(cost,axis=1)>=0).all()
            gs=gains[accept];gt=(ap[:,:,0]>K)
            verified=((ap>0)&(ap<=K)).any(2)
            sing=dict(streams=n,mean_spent=float(cost[:,-1].mean()),mean_unspent=float(B-cost[:,-1].mean()),adoptions=int(accept.sum()),adopted_direction=signs(gs),
                 beneficial_by_252=int((accept&(gains>0)&(cost<=252)).sum()),beneficial_by_378=int((accept&(gains>0)&(cost<=378)).sum()),mean_effect1000=float(R[:,a].mean()*1000))
            if a not in (8,9):
                sing.update(probes=int(gt.sum()),checks=int(verified.sum()),first_pass_probes=int(gt[:,:3].sum()),return_probes=int(gt[:,3:].sum()),returns_open=int(open_[:,3:].sum()),
                     probed_then_deferred=int((gt&~verified).sum()),checked_after_probing=int((gt&verified).sum()))
            table[k]=sing
        for a,b in [(0,1),(0,10),(0,2),(0,3),(0,4),(0,5),(0,8),(0,9),(6,7)]:
            v=R[:,a]-R[:,b];cost=z['cost'][:,ib,a,-1]-z['cost'][:,ib,b,-1]
            couples[ARMS[a]+'__'+ARMS[b]]=dict(future1000=ci(v*1000),future1000_panel=panel_ci(v*1000,block),spent=ci(cost),different_deployed_visits=int((dep[:,ib,a]!=dep[:,ib,b]).sum()),stream_future_direction=signs(v))
        dr=z['action'][ii,ib,6,ret];du=z['action'][ii,ib,7,ret];sd=z['masked_pair'][:,ib]
        # All past decisions, actions, deployed programs, and accounts must still match just before return.
        for j in range(n):
            for field in ('action','deps','cost','obs'):
                assert np.array_equal(z[field][j,ib,6,:ret[j]],z[field][j,ib,7,:ret[j]])
        prob=z['forecasts'][ii,ib,6,ret,(z['action'][:,ib,6,0,0]-K-1)]
        unprob=z['forecasts'][ii,ib,7,ret,(z['action'][:,ib,6,0,0]-K-1)]
        actual=z['ret_obs'][:,ib];dg=z['diag'][:,ib,0];aa=z['action'][:,ib,0]
        direct=((aa>0)&(aa<=K)).any(-1);paid=aa[:,:,0]>K
        pick=np.where(aa[:,:,1]>0,aa[:,:,1],aa[:,:,0])-1
        first_paid_no_check=paid[:,:3]&~direct[:,:3];rq=aa[:,:3,0]-K-1
        return_d=ord[:,3:];was=first_paid_no_check[ii[:,None],return_d];prq=rq[ii[:,None],return_d]
        prev_pick=pick[:,:3][ii[:,None],return_d];was_rejected=(direct[:,:3]&(z['gate'][:,ib,0,:3]<=0))[ii[:,None],return_d]
        rb=B-z['cost'][ii,ib,6,ret-1];restorable=rb>=168
        mechanism=dict(self_revisits_with_any_feasible_purchase=int((dg[:,3:,0,3]>0).sum()),self_revisits_with_feasible_full_trial=int((dg[:,3:,0,3]>K).sum()),
            delayed_revisits_with_any_feasible_purchase=int((rb>=42).sum()),delayed_revisits_with_feasible_full_trial=int(restorable.sum()),
            delayed_return_future_direction=signs(V[ii,6,ret]-V[ii,7,ret]),
            delayed_return_gain_on_full_trial_feasible1000=ci(1000*(V[ii,6,ret]-V[ii,7,ret])[restorable]),
            revisit_prechoice_changed_removing_previous_visits_at_same_state=int((dg[:,3:,0,0]!=dg[:,3:,0,1]).sum()),
            self_immediate_verify_decision_changed_removing_only_new_probe=int(((dg[:,:,1,0]!=dg[:,:,1,2])&paid).sum()),self_paid_probe_opportunities=int(paid.sum()),
            pending_paid_then_checked_on_return=int((was&direct[:,3:]).sum()),pending_became_tested_same_candidate=int((was&direct[:,3:]&(prq==pick[:,3:])).sum()),
            rejected_then_retested_same_candidate=int((was_rejected&direct[:,3:]&(prev_pick==pick[:,3:])).sum()),
            delayed_same_fee_n=n,delayed_return_prechoice_changes=int((dr[:,0]!=du[:,0]).sum()),
            delayed_return_plan_changes=int((dr!=du).any(1).sum()),delayed_return_final_changes=int((dep[ii,ib,6,ret]!=dep[ii,ib,7,ret]).sum()),
            delayed_actual_future_at_return1000=ci(1000*(V[ii,6,ret]-V[ii,7,ret])),
            delayed_actual_receipt_nll_read_unread=[float(-np.log(q.clip(1e-30)).mean()) for q in sd.T],
            delayed_nll_improvement=ci(np.log(sd[:,0].clip(1e-30))-np.log(sd[:,1].clip(1e-30))),
            delayed_prediction_tv=float((abs(prob-unprob).sum(1)/2).mean()),delayed_top1=[int((q.argmax(1)==actual).sum()) for q in (prob,unprob)])
        res[str(B)]=dict(arms=table,comparison=couples,mechanism=mechanism)
    train=p.rd(out/'train_done.json');field=p.rd(out/'field_done.json');rs=dict(primary=504,streams=n,unique_field_roots=3*n,train=train,field=field,budget=res,
        first_choice_changed_378_vs_630_same_history=int((z['action'][:,0,0,0,0]!=z['action'][:,2,0,0,0]).sum()))
    (out/'result.json').write_text(p.enc(rs),encoding='utf8');print(p.enc(res['504']));return rs
if __name__=='__main__':report(Path(sys.argv[1]))
