"""Precommitted decomposition: expected value attributable to information rather than paying a bill."""
from report456 import *
def run(out):
    z,g=join(out,'field');net=loadnet(out/'ck'/'self_final.pt');allv={}
    for j,b in enumerate(BUD):
        a=extract(z,j,'self');un=extract(z,j,'same_fee_unread');av,bv,y=payoff(z,a);av1,bv1,y1=payoff(z,un);ls=[]
        for i in np.flatnonzero(a['q']>=0):
            pub={k:z[k][i] for k in ('x','h','bh','bx','cue','obs','prefix')};P=forecasts(net,pub);K=plan(P,b-int(pub['prefix']),range(6))
            assert K['ask'] and K['q']==a['q'][i] and K['d']==a['d'][i]
            expinfo=K['voi'];cash=K['vantage']-expinfo;choices=np.unique(K['dec'])
            pr=P['mix'][K['d'],K['q']]
            p_change=pr[K['dec']!=K['unread']].sum()
            ls.append((i,expinfo,cash,len(choices),p_change,P['b']))
        res=dict(bought=len(ls))
        if len(ls):
            m=np.array(ls);i=m[:,0].astype(int);info=m[:,1];cash=m[:,2];same=m[:,3]==1
            res.update(prepared_one_nomination_for_all_receipts=int(same.sum()),nominal_buys_positive_on_cash_alone=int((cash>1.e-7).sum()),
                cash_only_nonsensitive=int(((cash>1e-7)&same).sum()),
                without_cash_effect_positive_info=int((info>1.e-7).sum()),B_negative_pred=int((m[:,5]<0).sum()),
                expected_info_per1000=float(1000*info.mean()),expected_cash_only_per1000=float(1000*cash.mean()),
                forecast_probability_change=float(m[:,4].mean()),actual_probability_change=float((a['nom'][i]!=un['nom'][i]).mean()),
                actual_info_delta_per1000=bounds(y[i]-y1[i],g[i]))
        allv[str(b)]=res
    p.wr(out/'purchase_motives.json',allv);print(p.enc(allv))
if __name__=='__main__':
    import sys
    torch.set_num_threads(1);run(Path(sys.argv[1]).resolve())
