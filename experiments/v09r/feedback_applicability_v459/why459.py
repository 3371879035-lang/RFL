"""Post-result diagnosis of the trust bottleneck, using only logged forecasts and actual second trials. No new learner or fitted coefficient."""
from model459 import *
import json
def run(out):
    sc=load(out/'ck'/'final.pt')[0].scale.numpy()
    rec={how:{k:[] for k in range(3)} for how in ('self','funded')};examples=[]
    for d in sorted(out.glob('field_[0-9][0-9][0-9]')):
        for sh in p.rd(d/'manifest.json')['shards']:
            if not sh['rows']:continue
            with np.load(d/sh['file']) as f:z={k:f[k] for k in ('roots','switch','act','ref','sy','wt','predloss','vd','yb','by','oldtab')}
            rt=z['roots'][:,0];reg=z['switch'];where={(int(r),int(g)):i for i,(r,g) in enumerate(zip(rt,reg))};fore={};tr={}
            gz=d/f"raw_{sh['i']}.jsonl.gz";assert p.dig(gz)==sh['raw']
            with gzip.open(gz,'rb') as f:
                for line in f:
                    if line.startswith(b'["committed_forecasts",'):
                        _,(key,k,j,q,nom,pr,pred,imp,tau)=json.loads(line)
                        if k==1 and j%3==0:fore[(tuple(key),j)]=(q,np.array(pr),np.array(pred),np.array(imp),tau)
                    elif line.startswith(b'["enacted",'):
                        pre=line.split(b',',5);t=int(pre[3]);key=(int(pre[1][1:]),int(pre[2]))
                        if t not in (111,112) or key not in where:continue
                        _,row=json.loads(line);tr[(*key,t,row[3])]=compact(row[4])
            for (key,j),(q,pr,pred,imp,tau) in fore.items():
                i=where[key];ix=j//3;pair=w.Q[q];f0=tr[(*key,111,pair[1])]-tr[(*key,111,pair[0])];f1=tr[(*key,112,pair[1])]-tr[(*key,112,pair[0])]
                dp=pred[:,1]-pred[:,0];dobs=(((dp-f0)/sc)**2)@imp;cnf=z['wt'][i,1,j];a,b=float(pr[0]),float(cnf[1])
                assert np.isclose(dobs[0]-dobs[1],cnf[2],atol=5e-5)
                def mse(f):return float(np.mean(((f-f1)/sc)**2))
                errors=np.array([mse(d) for d in dp]);prior=mse(a*dp[0]+(1-a)*dp[1]);post=mse(b*dp[0]+(1-b)*dp[1])
                assert np.allclose([prior,post],z['predloss'][i,1,j],atol=2e-5)
                hard=mse(dp[dobs.argmin()]) if dobs[0]!=dobs[1] else prior
                item=[tau,np.mean(np.abs((dp[1]-dp[0])/sc)),abs(b-a),abs(.5*tau*(dobs[0]-dobs[1])),prior,post,hard,errors.min(),*errors]
                rec['funded'][ix].append(item)
                if z['act'][i,0,1,j,0,0]>=0:rec['self'][ix].append(item)
                ar=z['act'][i,0,1,j];v=500*(z['yb'][i,ar[:,4]].mean(-1)+(ar[:,6]>0)*z['by'][i].mean())
                if v[0]!=v[1]:
                    a0,a1=ar[1],ar[0];examples.append(dict(root=key[0],rule=key[1],seed=SEEDS[ix],question=list(pair),receipt=int(z['sy'][i]),paid=int(a1[1]),prior_history=a,after_history=b,
                        pre_post_nom=[int(a0[2]),int(a1[2])],pre_post_A=[int(a0[4]),int(a1[4])],A_checks_sealed=z['vd'][i,a0[3]].tolist(),A_checks_real=z['vd'][i,a1[3]].tolist(),
                        pre_post_B=[int(a0[6]),int(a1[6])],steps_sealed_real=[int(a0[9]),int(a1[9])],A_relative_sum32=[int(z['yb'][i,t[4]].sum()) for t in (a0,a1)],
                        B_relative_sum32=[int((t[6]>0)*z['by'][i].sum()) for t in (a0,a1)],effect=float(v[0]-v[1])))
    cols=('temperature','expert_diff_abs_standardized','absolute_weight_change','abs_log_odds_shift','mse_prior','mse_posterior','mse_hard_pick_by_first_observation','mse_oracle_better_expert_second','mse_old_expert','mse_current_expert')
    report={}
    for how,di in rec.items():
        report[how]=[]
        for j,ls in di.items():
            a=np.array(ls);report[how].append(dict(seed=SEEDS[j],n=len(a),mean=dict(zip(cols,a.mean(0).tolist())),median=dict(zip(cols,np.median(a,axis=0).tolist()))))
    p.wr(out/'trust_audit.json',dict(type='posthoc read only; hard-pick is a prediction diagnostic and never an action policy',samples=report,native_improved_or_worse_self=examples))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
