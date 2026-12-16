"""Read V241 saved records only: diagnose temporal and scope-credit coupling."""
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'joint_context_prior_v241'


def softmax(x):
    e=np.exp(x-np.max(x,axis=-1,keepdims=True)); return e/e.sum(-1,keepdims=True)


def main():
    contract=json.loads((OLD/'contract.json').read_text())
    result={}; max_error=0.; rows_read=0
    for task in ('rule_reversal','localized_reversal','stochastic_reversal','nuisance_shift','delayed','contextual'):
        rows=[]
        for seed in contract['seeds']:
            hist=[]; errors=[]; keys=[]
            with gzip.open(OLD/f'run1/{task}_{seed}/joint_prior_outcome.jsonl.gz','rt',encoding='utf-8') as f:
                for line in f:
                    row=json.loads(line); d=row['detail']; a=row['event']['action']; n=len(hist)
                    if n:
                        loss=np.array(d['loss_before'])[a].reshape(7,3)
                        count=np.array(d['scope_multiplicity'])[:,a]
                        log_z=np.log((np.exp(-24*(loss-loss[:1]))/count[:,None]).sum(0))
                        reconstructed=softmax(-24*loss[0]+log_z)
                        actual=np.array(d['allocation'])[a].reshape(7,3).sum(0)
                        max_error=max(max_error,float(np.max(np.abs(actual-reconstructed))))
                        g=np.exp(-np.arange(n-1,-1,-1)/12); g/=g.sum()
                        global_loss=g@np.array(errors)[:,:3]
                        global_time=softmax(-24*global_loss); conditional_time=softmax(-24*loss[0])
                        profile=np.array(d['profile_before']); k=np.array(keys)
                        pd=np.abs(k-profile).sum(-1)*4/21
                        h=np.exp(-np.arange(n-1,-1,-1)/12)*np.exp(-pd)*np.array([e['action']==a for e in hist])
                        raw_g=np.exp(-np.arange(n-1,-1,-1)/12); rem=raw_g-h
                        b=h+rem/(1+rem.sum()); b/=b.sum()
                        old_mask=np.array([e['episode']<64 for e in hist])
                        err=np.array(d['outcome_score']['error'])[:3]
                        rows.append(dict(ep=row['episode'],old_time=actual,conditional_time=conditional_time,global_time=global_time,
                            scope_log_partition=log_z,profile_pre64_mass=float(b@old_mask),global_pre64_mass=float(g@old_mask),
                            latest_profile_weight=float(b[-1]),latest_global_weight=float(g[-1]),
                            full_candidate_error_old_marginal=float(actual@err),full_candidate_error_conditional=float(conditional_time@err),
                            full_candidate_error_global=float(global_time@err)))
                    errors.append(d['outcome_score']['error']); keys.append(d['profile_before'])
                    hist.append(dict(action=a,episode=row['episode'])); rows_read+=1
        result[task]={}
        for name,(lo,hi) in {'first32':(0,32),'prechange32':(32,64),'change16':(64,80),'next16':(80,96),'last32':(96,128)}.items():
            selected=[r for r in rows if lo<=r['ep']<hi]
            result[task][name]={key:np.asarray([r[key] for r in selected]).mean(0).tolist() for key in selected[0] if key!='ep'}
            result[task][name]['queries']=len(selected)
    assert max_error<1e-6,max_error
    out=dict(source='V241 immutable stored records; outcome-scored hierarchical variant only',rows_read=rows_read,
        max_reconstruction_error=max_error,summary=result,new_environment_calls=0,parameter_updates=0,
        interpretation='Posthoc common-history arithmetic, not a new policy trial. Marginal-time random-full-candidate errors are diagnostics, not mixture policy returns. Episode64 used by evaluator analysis only.')
    with (HERE/'prior_diagnostic.json').open('x',encoding='utf-8',newline='\n') as f: json.dump(out,f,indent=2); f.write('\n')
    for task,windows in result.items():
        for name in ('change16','next16'):
            w=windows[name]
            print(task,name,json.dumps({k:v for k,v in w.items() if k in ('old_time','conditional_time','global_time','profile_pre64_mass','global_pre64_mass','full_candidate_error_old_marginal','full_candidate_error_conditional','full_candidate_error_global')}))
    print('max reconstruction error',max_error)


if __name__=='__main__': main()
