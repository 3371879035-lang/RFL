"""All rejected and selected questions already have matched physical arms. No extra queries."""
from report453 import *
from train453 import data,cat
import sys
def main(o):
    zs=[data(d,p.rd(d/'manifest.json')['shards']) for d in sorted(o.glob('field_???'))]
    z=cat(zs);pol=z['policy'];rt=z['root'];y=z['Y'].mean(2);cost=pol[:,:,4];j=1000*(1-cost/BUD)*y;idx=ARMS.index
    q=idx('forced_plan');f=idx('forced_fixed');d=idx('direct');buy=z['would_buy'];n=z['picked']>=16
    out={}
    for group,where in [('all',np.ones(len(rt),bool)),('selected',buy),('declined',~buy),('new_question',n),('old_question',~n)]:
        if not where.any():out[group]=dict(n=0);continue
        def c(x):return ci(x[where],rt[where])
        true=j[:,q]-j[:,d];fut=y[:,q]-y[:,d];same=pol[:,q,2]==pol[:,d,2]
        out[group]=dict(n=int(sum(where)),roots=len(set(rt[where])),estimated_gain1000=c(z['topv']*1000),actual_gain1000=c(true),
            content_over_fixed1000=c(j[:,q]-j[:,f]),fixed_over_direct1000=c(j[:,f]-j[:,d]),actual_added_cost_steps=c(cost[:,q]-cost[:,d]),
            realized_J_better_tie_worse=[int(sum(where&x)) for x in (true>0,true==0,true<0)],
            changed_deployment_better_tie_worse=[int(sum(where&~same&x)) for x in (fut>0,fut==0,fut<0)])
    d=z['pt']-z['pt0'][:,None];target=(z['pair_y'][:,0]-z['pair_y'][:,1]).mean(1)
    direction=(2*d*(target-z['pt0'])[:,None]).mean(1);size=(d*d).mean(1)
    out['rival_revision']=dict(toward_prior_error=ci(direction,rt),squared_revision=ci(size,rt),mse_gain=ci(direction-size,rt),
        mean_absolute_revision=ci(np.abs(d).mean(1),rt))
    p.wr(o/'paid_value.json',out);print(p.enc(out))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
