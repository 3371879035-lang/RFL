"""Post-result diagnosis of actual choices; no new environment or policy execution."""
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'post_early32':(64,96),'all':(0,128)}


def main():
    contract=json.loads((HERE/'contract.json').read_text()); output=HERE/'run1'
    chains={v:{w:dict(episodes=0,first_correct=0,success=0) for w in WINDOWS} for v in contract['variants']}
    for seed in contract['seeds']:
        permutation=np.random.default_rng(seed).permutation(3)
        for variant in contract['variants']:
            with gzip.open(output/f'delayed_{seed}'/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                rows=[json.loads(line) for line in f]
            for first,second in zip(rows[::2],rows[1::2]):
                assert first['step']==0 and second['step']==1 and first['episode']==second['episode']
                ci=int(first['event']['source'][0]>0)
                correct_first=first['event']['action']==permutation[ci]
                success=correct_first and second['event']['action']==permutation[(ci+2)%3]
                assert float(success)==second['score']
                for name,(lo,hi) in WINDOWS.items():
                    if lo<=first['episode']<hi:
                        entry=chains[variant][name]; entry['episodes']+=1
                        entry['first_correct']+=int(correct_first); entry['success']+=int(success)
    for windows in chains.values():
        for entry in windows.values():
            entry['first_accuracy']=entry['first_correct']/entry['episodes']
            entry['second_accuracy_given_first_correct']=entry['success']/entry['first_correct']
            entry['success_rate']=entry['success']/entry['episodes']
    # Query-only counterfactual, not an executed comparison: same factual past and
    # logged mixture allocation, remove only the empirical prior contribution.
    components={}; max_error=0.
    for task in ('rule_reversal','nuisance_shift'):
        components[task]={}
        for variant in ('joint_prior_outcome','joint_prior_joint'):
            samples=[]
            for seed in contract['seeds']:
                permutation=np.random.default_rng(seed).permutation(3); hist=[]
                with gzip.open(output/f'{task}_{seed}'/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        row=json.loads(line); event=row['event']; n=len(hist)
                        if n:
                            sources=np.array([e['source'] for e in hist]); actions=np.array([e['action'] for e in hist])
                            feedback=np.array([e['feedback'] for e in hist]); x=np.array(event['source'])
                            masks=np.concatenate((np.ones((1,5)),np.zeros((1,5)),np.eye(5)))
                            ds=(np.abs(x-sources)@masks.T).T*4
                            local=np.exp(-ds[0]); scopes=np.exp(-np.repeat(ds,3,axis=0))
                            ages=np.arange(n-1,-1,-1); taus=np.tile([4.,32.,128.],7)
                            fresh=np.exp(-ages[None]/taus[:,None]); direct=local[None]*fresh
                            rem=(1-local)[None]*scopes*fresh; rem[:3]=0
                            identity=np.eye(3)[actions]; dm=direct@identity; rm=rem@identity
                            allocation=np.array(row['detail']['allocation']); alpha=.1
                            direct_event=direct[:,None]*identity.T[None]/(dm+alpha)[...,None]
                            shared_event=(alpha/(dm+alpha))[...,None]*rem[:,None]*identity.T[None]/(rm+alpha)[...,None]
                            reward=feedback@np.array(row['goal'])
                            direct_q=(allocation.T*(direct_event@reward)).sum(0)
                            shared_q=(allocation.T*(shared_event@reward)).sum(0)
                            max_error=max(max_error,float(np.max(np.abs(direct_q+shared_q-row['q']))))
                            ci=int(x[0]>0)
                            if task=='rule_reversal' and row['episode']>=64: ci=(ci+1)%3
                            correct=int(permutation[ci]); actual=int(np.argmax(row['q'])); local_choice=int(np.argmax(direct_q))
                            shared_mass=(allocation.T*shared_event.sum(-1)).sum(0)
                            samples.append(dict(ep=row['episode'],help=int(actual==correct and local_choice!=correct),
                                harm=int(actual!=correct and local_choice==correct),same=int(actual==local_choice),
                                mass=float(shared_mass[actual]),actual_correct=int(actual==correct),local_correct=int(local_choice==correct)))
                        hist.append(event)
            components[task][variant]={}
            for name,(lo,hi) in WINDOWS.items():
                rows=[r for r in samples if lo<=r['ep']<hi]
                components[task][variant][name]={k:sum(r[k] for r in rows) for k in ('help','harm','same','actual_correct','local_correct')}
                components[task][variant][name].update(queries=len(rows),mean_shared_mass_chosen_q=float(np.mean([r['mass'] for r in rows])))
    assert max_error<4e-5,max_error
    result=dict(delayed_actual_chain=chains,query_only_prior_contribution=components,max_q_component_error=max_error,
        new_environment_calls=0,parameter_updates=0,
        interpretation='Posthoc mechanism diagnosis, not a new intervention experiment. Correct choices use evaluator mechanics only after all runs. Removing a prior at a logged query holds history/allocation fixed; it does not estimate a counterfactual learning curve.')
    with (output/'diagnostic.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
