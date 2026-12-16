"""Inspect a genuine practice block -> real adoption -> actual next ordinary decision/feedback.
Only gate coefficients are ablated; freeze the NEW conditional action head. No new environment session.
"""
from credit371 import *
def one(arg):
    waves,source=arg;root=R/str(source);tot=defaultdict(Counter);examples=[]
    for b in range(waves-1):
        ch=read(root/f'{b:03}_adopt.json');ks=[k for k in K if ch[k]['kept']==b]
        if not ks:continue
        a=load(root/f'{b:03}_entry.npz');w=load(root/f'{b:03}_tested.npz')
        path=root/f'{b+1:03}_field';f=load(path/'forecast.npz');z=load(path/'decided.npz');o=load(path/'terminal.npz')
        rr=read(root/f'{b:03}_practice'/'done.json')['metrics'];y=bit_utility(o['z0'],o['z1'],f['goal'])
        for k in ks:
            tag=k+'_live';q=f[tag+'_learned_ask'];B=f[tag+'_b'];V=f[tag+'_v'];avg=f[tag+'_avg'];prob=w[k+'_proposal_freq'];payoff=f[tag+'_m']
            eta=np.divide(V,B,out=np.zeros_like(V),where=B>0);spread=np.sqrt(((payoff-avg[:,None])**2)@prob)
            X=np.column_stack([np.ones(len(q)),eta,abs(avg),spread,B,np.where(f['goal']==1,1.,-1.)])
            before=B*np.clip(eta+X@a[k+'_proposal_gate'],-1,1);after=B*np.clip(eta+X@w[k+'_proposal_gate'],-1,1)
            assert np.allclose(after,f[tag+'_G'],rtol=0,atol=1e-10)
            prior=allocate(before,f['coin'],q,False)
            # Identical zero-cost public lotteries; a numeric tie between 0 values never qualifies above price.
            new=q&~prior;stopped=prior&~q;actual=(z[tag+'_learned'].astype(int)-z[tag+'_never'].astype(int))*y
            changed=z[tag+'_learned']!=z[tag+'_never']
            t=tot[k];t.update(adopted_waves_with_next=1,next_eligible=len(y),newly_bought=int(new.sum()),stopped_reading=int(stopped.sum()),actual_changed=int((new&changed).sum()),better=int((new&(actual>0)).sum()),worse=int((new&(actual<0)).sum()),neutral_action_change=int((new&changed&(actual==0)).sum()))
            for sign in (1,-1):
                j=np.flatnonzero(new&(actual==sign))
                if len(j) and not any(r['k']==k and r['gain']==sign for r in examples):
                    j=int(j[0]);ad=ch[k]
                    examples.append(dict(source=source,k=k,wave=b,next_field=b+1,trial_ticks=ad['trial_delta_ticks'],practice_counts=rr[k],root=int(f['root'][j]),goal=int(f['goal'][j]),both_public=[f['op'][j].tolist(),f['arr'][j].tolist()],value_before_last_calibration_batch=float(before[j]),value_after=float(after[j]),price=C['charge_ticks']/C['outcome_ticks'],lookup_would_be_bought_without_batch=False,was_bought=True,actual_read=int(z['notice'][j]),no_read_action=int(z[tag+'_never'][j]),actual_action=int(z[tag+'_learned'][j]),no_request_terminal=int(o['z0'][j]),request_terminal=int(o['z1'][j]),gain=sign))
    return tot,examples
def main():
    w=read(R/'training_end.json')['waves']
    with ProcessPoolExecutor(max_workers=8) as ex:out=list(ex.map(one,((w,i) for i in C['sources'])))
    total={k:dict(sum((a.get(k,Counter()) for a,_ in out),Counter())) for k in K}
    examples=sum((b for _,b in out),[])
    save(O/'feedback_chain.json',dict(totals=total,examples=examples,note='Genuine prior practice and whole selection; counterfactual fixes learned response head and removes only last calibration update. Only actually bought/acted options assigned realized gains.'))
if __name__=='__main__':main()
