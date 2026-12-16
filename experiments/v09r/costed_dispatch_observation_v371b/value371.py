"""Matched price/choice attribution on sealed blind only. No queries sent, models fitted or policies selected."""
from read371 import *
def one(src,waves):
    dd=R/str(src)/f'{waves:03}_blind';f=load(dd/'forecast.npz');z=load(dd/'decided.npz')
    o=load(dd/'terminal.npz');s=load(dd/'audit_only.npz')['notice'];y=bit_utility(o['z0'],o['z1'],f['goal'])
    n=len(y);where={int(r):j for j,r in enumerate(f['root'])};mv=np.full((n,2),-1,int)
    with gzip.open(dd/'routes.jsonl.gz','rt',encoding='utf8') as ff:
        for line in ff:
            a=json.loads(line)
            if a['ev']=='path' and a['r'] in where:
                j=where[a['r']];i=int(a['slot'] is not None);mv[j,i]=a['tr'][1][2]
                assert mv[j,i]==a['rc']['executed']
    assert (mv>=0).all()
    rows=[]
    for k in K:
        for typ in ('live','proposal'):
            tag=k+'_'+typ
            m=z[tag+'_never'];a=f[tag+'_a'][np.arange(n),s-3];q=f[tag+'_learned_ask'];dy=(a.astype(int)-m.astype(int))*y
            g=f[tag+'_G'];v=f[tag+'_v'];r=float(q.sum());cost=r*C['charge_ticks']/C['outcome_ticks'];struct=np.zeros(n,bool);expect=var=0.
            for begin in range(0,n,C['slate']):
                end=min(n,begin+C['slate']);ix=slice(begin,end);take=int(q[ix].sum());N=end-begin
                struct[begin+np.lexsort((f['coin'][ix],-v[ix]))[:take]]=True
                expect+=take*dy[ix].mean()
                if N>1:var+=take*(1-take/N)*dy[ix].var(ddof=1)
            changed=q&(a!=m);paid_delta=dy[q].sum()
            observed=dict(source=src,k=k,bundle=typ,n=n,reads=int(r),paid_gain=int(paid_delta),fee=cost,paid_ticks=int(40*paid_delta-r),
                random_same_count_realized=int(dy[f[tag+'_random_ask']].sum()),random_same_count_expect=float(expect),random_draw_variance=float(var),structural_same_count=int(dy[struct].sum()),
                different_from_structural_matched=int(np.count_nonzero(q!=struct)),changed_requests=int(changed.sum()),
                changed_tick1_actuator=int((changed&(mv[:,0]!=mv[:,1])).sum()),same_actuator_but_new_request=int((changed&(mv[:,0]==mv[:,1])).sum()),
                were_already_wrong=int(((m!= (y>0)) & (y!=0)).sum()),oracle_action_surplus=int(np.maximum(dy,0).sum()),
                future_read_helped_if_everyone_reads=int((dy>0).sum()),future_read_harmed_if_everyone_reads=int((dy<0).sum()),
                n_no_direction_leverage=int((f[tag+'_b']==0).sum()),picked_no_direction_leverage=int((q&(f[tag+'_b']==0)).sum()))
            rows.append(observed)
    return rows
def main():
    b=read(R/'training_end.json')['waves'];rows=sum([one(i,b) for i in C['sources']],[])
    csvout(O/'allocation_by_source.csv',rows)
    result={}
    for k in K:
        for t in ('live','proposal'):
            rr=[z for z in rows if (z['k'],z['bundle'])==(k,t)]
            tot={f:sum(r[f] for r in rr) for f in rr[0] if f not in ('source','k','bundle')}
            p=tot['reads'];tot['break_even_price_for_this_fixed_rule']=tot['paid_gain']/p if p else None
            tot['allocation_over_expected_random']=tot['paid_gain']-tot['random_same_count_expect']
            tot['allocation_over_matched_structural']=tot['paid_gain']-tot['structural_same_count']
            tot['random_draw_sd_conditional']=float(np.sqrt(tot.pop('random_draw_variance')))
            tot['sources_costed_win_tie_loss_vs_no_read']=[sum((r['paid_ticks']>0)-(r['paid_ticks']<0)==j for r in rr) for j in (1,0,-1)]
            result[k+'/'+t]=tot
    save(O/'allocation.json',result)
if __name__=='__main__':main()
