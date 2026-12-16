from report456 import join,bounds
from optional456 import KEY2,BR,np,p,Path
def report(out):
    z,g=join(out,'field');n=len(g);ii=np.arange(n);ds={};vs={};summary={};pair={}
    for j,name in enumerate(BR):
        r=z['acts'][:,j];a=dict(zip(KEY2,r.T));sel=a['q']>=0;ids=ii[sel];q=a['q'][sel].astype(int)
        assert np.array_equal(a['symbol'][sel],z['z'][ids,0,q]) and np.array_equal(a['fee'][sel],z['qfee'][ids,0,q])
        k=a['sent'].astype(int);bd=a['Bsent'].astype(bool);remain=504-z['prefix']-a['fee']
        assert np.array_equal(k,np.where(remain>=168,a['nom'],0))
        assert np.array_equal(a['deployed'],np.where(z['vd'][ii,k].sum(-1)>0,k,0))
        assert np.array_equal(bd,np.array(a['B_intent'],bool)&(remain-z['vfee'][ii,k].sum(-1)>=168))
        assert np.array_equal(a['Bdeployed'],2*(bd&(z['bv'].sum(-1)>0)))
        assert np.array_equal(a['used'],z['prefix']+a['fee']+z['vfee'][ii,k].sum(-1)+bd*z['bc'].sum(-1))
        av=z['yb'][ii,a['deployed'].astype(int)].mean(-1)
        bv=z['by'].mean(-1)*(a['Bdeployed']>0);both=500*(av+bv);ds[name]=a;vs[name]=(av,bv,both)
        summary[name]=dict(asked=int(sel.sum()),nonF=int((a['q']>=3).sum()),prepared_same=int(a['all_symbols_same'].sum()),
                  has_positive_cash_only=int(a['cash_only_positive'].sum()),B_wanted=int(a['B_intent'].sum()),B_practiced=int(bd.sum()),
                  B_deployed=int((a['Bdeployed']!=0).sum()),A_sent=int((k!=0).sum()),A_deployed=int((a['deployed']!=0).sum()),
                  avg_cost=float(a['used'].mean()),ext_per1000=bounds(both,g),A_benefit=int((av>0).sum()),A_harm=int((av<0).sum()),
                  B_benefit=int((bv>0).sum()),B_harm=int((bv<0).sum()))
    for l,r in [('must_self','must_unread'),('can_self','can_unread'),('can_self','must_self'),('can_self','can_ordinary'),
                ('can_self','can_direct'),('can_force_read','can_force_unread'),('can_direct','must_direct')]:
        a,b=ds[l],ds[r];av,bv,v=vs[l];av1,bv1,v1=vs[r];de=v-v1
        if r.endswith('unread'):
            for k in ['q','d','fee','symbol','pre']:assert np.array_equal(a[k],b[k])
        pair[l+' - '+r]=dict(change_nom=int((a['nom']!=b['nom']).sum()),change_A_dep=int((a['deployed']!=b['deployed']).sum()),
            change_B_dep=int((a['Bdeployed']!=b['Bdeployed']).sum()),better_flat_worse=[int((de>0).sum()),int((de==0).sum()),int((de<0).sum())],
            delta_per1000=bounds(de,g),cost_delta_steps=bounds(a['used']-b['used'],g),A_better_worse=[int((av>av1).sum()),int((av<av1).sum())],
            B_better_worse=[int((bv>bv1).sum()),int((bv<bv1).sum())])
    gate=z['vd'].sum(-1)>0;ordinary=z['yb'].mean(-1);possible=(gate&(ordinary>0)).any(-1)
    can=ds['can_self'];missed=possible&(vs['can_self'][0]<=0);relinq=(ds['must_self']['Bsent']>0)&(can['Bsent']==0)
    opp=dict(any_ungated_future_better=int((ordinary>0).any(-1).sum()),any_pass=int(gate.any(-1).sum()),gate_and_positive=int(possible.sum()),
             optional_A_positive=int((vs['can_self'][0]>0).sum()),possible_but_A_not_positive=int(missed.sum()),
             relinquished_from_must_B=int(relinq.sum()),relinquished_B_would_pass=int((relinq&(z['bv'].sum(-1)>0)).sum()),
             relinquished_B_would_improve=int((relinq&(z['bv'].sum(-1)>0)&(z['by'].mean(-1)>0)).sum()),
             relinquished_B_would_harm=int((relinq&(z['bv'].sum(-1)>0)&(z['by'].mean(-1)<0)).sum()))
    outj=dict(n_settings=n,streams=len(np.unique(z['roots'][:,0])),clusters=len(np.unique(g)),metrics=summary,paired=pair,opportunity=opp)
    p.wr(out/'results.json',outj);print(p.enc(outj),flush=True)
if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]).resolve())
