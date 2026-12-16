"""Summarize both retained executions and the corrected candidate; no new actions."""
import gzip,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    old=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'))
    new=json.loads((HERE/'canonical_run1/result.json').read_text(encoding='utf-8'))
    summaries=old['summary']
    for task in c['tasks']:summaries[task].update(new['summary'][task])
    compared=changed_counts=changed_policy=changed_actions=0;max_policy_change=0.;worst_count_difference=0
    for task in c['tasks']:
        for seed in c['seeds']:
            pa=HERE/'run1'/f'{task}_{seed}'/'v245_combination.jsonl.gz'
            pb=HERE/'canonical_run1'/f'{task}_{seed}'/'v245_canonical.jsonl.gz'
            with gzip.open(pa,'rt',encoding='utf-8') as fa,gzip.open(pb,'rt',encoding='utf-8') as fb:
                aa=[json.loads(s) for s in fa];bb=[json.loads(s) for s in fb]
            assert len(aa)==len(bb)
            for a,b in zip(aa,bb):
                assert (a['episode'],a['step'],a['draw'])==(b['episode'],b['step'],b['draw'])
                for field in ('source','next','feedback','terminal'):assert a['event'][field]==b['event'][field]
                changed_actions+=int(a['event']['action']!=b['event']['action'])
                delta=float(np.max(np.abs(np.array(a['policy'])-b['policy'])))
                max_policy_change=max(max_policy_change,delta);changed_policy+=int(delta>0)
                ca=np.array(a['detail']['scope_multiplicity']);cb=np.array(b['detail']['scope_multiplicity'])
                changed_counts+=int(np.any(ca!=cb));worst_count_difference=max(worst_count_difference,int(np.max(np.abs(ca-cb))))
                compared+=1
    paired={};mse={}
    for task in c['tasks']:
        paired[task]={};mse[task]={}
        for variant in ['v235_age','v241_outcome','v244_path','v245_canonical']:
            root=HERE/('canonical_run1' if variant=='v245_canonical' else 'run1')
            vals=[json.loads((root/f'{task}_{s}'/f'{variant}.json').read_text(encoding='utf-8'))['prediction_mse'] for s in c['seeds']]
            mse[task][variant]={w:float(np.mean([r[w] for r in vals])) for w in vals[0]}
            if variant=='v245_canonical':continue
            paired[task][variant]={}
            for w in ['first32','middle32','post_early32','last32','all']:
                ds=[summaries[task]['v245_canonical']['per_seed'][str(s)][w]-summaries[task][variant]['per_seed'][str(s)][w] for s in c['seeds']]
                paired[task][variant][w]=dict(mean=float(np.mean(ds)),positive=sum(d>0 for d in ds),zero=sum(d==0 for d in ds),negative=sum(d<0 for d in ds),per_seed=ds)
    out=dict(summary=summaries,comparisons=paired,prediction_mse=mse,
        corrected_vs_initial=dict(records=compared,changed_scope_count_records=changed_counts,max_count_difference=worst_count_difference,changed_policy_records=changed_policy,max_policy_difference=max_policy_change,changed_actions=changed_actions),
        total_new_environment_episodes=old['actual_episodes']+new['actual_episodes'],total_new_environment_actions=old['actual_actions']+new['actual_actions'],
        parameter_updates=0,new_environment_calls_in_analysis=0,
        limitation='Policy and MSE are measured on each method own histories; no causal attribution from their aggregate correlation. Same-seed paired differences descriptive, not formal population certification.')
    with (HERE/'analysis.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k not in ('summary','comparisons','prediction_mse')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
