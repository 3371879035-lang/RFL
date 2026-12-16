"""Does reversing two competing accounts help on a different physically tried intervention? Readback, not training."""
from analyze448 import Cluster, load_data, np, relevant, J, ROOT, wr, enc, ARMS
from learner448 import Planner, tf, ti, K
import torch

def main():
    d=load_data('field',('rt','X','reserve','check','ante','modes','rival','rho','s','nom','fin','Y'))
    net=Planner('round_b'); bank=net.B; n=len(d['rt']); ix=np.arange(n); clu=Cluster(d['rt'])
    u,v=d['modes'].T
    pre=np.log(d['ante'][ix,u]/d['ante'][ix,v])
    post=pre+d['rho'][:,0]; flip=d['rival']&((pre>=0)!=(post>=0))
    pre_mode=np.where(pre>=0,u,v);post_mode=np.where(post>=0,u,v);adv=[]
    with torch.inference_mode():
        for t in range(0,n,96):
            i=ix[t:t+96]; cols=np.array([relevant(int(r)) for r in d['reserve'][i]])
            ids=d['reserve'][i,None]*J+cols
            _,_,h,_,_=net.net.heads(tf((d['X'][i]-bank['mx'])/bank['sx']))
            p=net.net.laws(h,ti(ids)).exp().permute(0,2,1,3).reshape(len(i),K,24,6,3).sum(-1).numpy()
            raw=np.take_along_axis(d['check'][i]//3,cols[:,None,:],2)
            y=np.stack([(raw==s).mean(1) for s in range(6)],-1)
            def err(m):
                pr=p[np.arange(len(i)),m[i]]
                return (pr*pr-2*pr*y).sum(-1).mean(-1)
            adv.extend(err(pre_mode)-err(post_mode))
    adv=np.array(adv);j=ARMS.index('masked');Y=d['Y'].mean(1);val=Y[ix,d['fin'][:,0]]-Y[ix,d['fin'][:,j]]
    out={'views':n,'reversals':int(flip.sum()),'paired_by_root':True,'table':{}}
    for k,g in [('all_reversals',flip),('reversal_with_actual_end_tie',flip&(d['s'][:,0]%3==1)),('reversal_with_different_end',flip&(d['s'][:,0]%3!=1))]:
        out['table'][k]=dict(views=int(g.sum()),roots=len(set(d['rt'][g])),new_single_account_predicted_other_intervention_better_same_worse=[int((g&m).sum()) for m in (adv>1e-10,abs(adv)<=1e-10,adv< -1e-10)],mean_single_account_error_reduction_x1000=clu.ci(1000*adv,g),different_nominee_than_same_receipt_unread=int((g&(d['nom'][:,0]!=d['nom'][:,j])).sum()),different_verified_action=int((g&(d['fin'][:,0]!=d['fin'][:,j])).sum()),actual_future_vs_unread_x1000=clu.ci(1000*val,g))
    out['scope']='Descriptive readback in the live-selected reversal subset. Proper scores compare the two rival individual modes on 4 physically separate held-out disturbances and 24 channels/times. They are not causal truths; the deployed policy uses all modes. No new fitting, no selection on held-out outcomes.'
    wr(ROOT/'reversals.json',out);print(enc(out))
if __name__=='__main__':main()

