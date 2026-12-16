"""NumPy reconstruction of saved forecasts and scores; no learner/world execution."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import arithmetic

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}


def main():
    contract=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    c=contract['model']; ad=contract['adaptation']; output=HERE/'run1'
    result=json.loads((output/'result.json').read_text(encoding='utf-8'))
    pins=json.loads((output/'inputs.json').read_text(encoding='utf-8'))
    assert pins=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pins}
    worst={k:0. for k in ('allocation','losses','joint_mean','profile','joint_score','outcome_score','outcome_mean','unknown_mass','temporal_allocation','mean_score','path_credit','credit_mass','credit_step','horizons')}
    records=episodes=joint_checked=outcome_checked=trajectory_checked=0; runs={}; traces={}; policies={}
    def check(key,actual,expected):
        error=float(np.max(np.abs(np.asarray(actual)-expected))); worst[key]=max(worst[key],error)
    for task_index,task in enumerate(contract['tasks']):
        for seed in contract['seeds']:
            for variant in contract['variants']:
                folder=output/f'{task}_{seed}'; run=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert run['weights_before']==run['weights_after'] and run['parameter_updates']==0
                hist=[]; errors={k:[] for k in ('joint','outcome','mean')}; keys=[]; terminals=[]
                rng=np.random.default_rng(930000+seed+1000*task_index)
                ep=step=0; completed_end=0; choices=[]; policy_rows=[]
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as stream:
                    for line in stream:
                        row=json.loads(line); event=row['event']; n=len(hist); action=event['action']
                        assert row['episode']==ep and row['step']==step
                        assert event['id']==f'{task}/{seed}/{variant}/{ep}/{step}'
                        if step: assert event['source']==hist[-1]['next']
                        assert row['memory_events_after']==n+1 and row['parameter_updates']==0
                        assert row['draw']==float(rng.random())
                        policy=np.array(row['policy']); assert abs(policy.sum()-1)<1e-6 and policy.min()>=0
                        assert action==int(np.searchsorted(np.cumsum(policy),row['draw'],side='right'))
                        choices.append((action,row['score'])); policy_rows.append(row['policy'])
                        assert abs(row['score']-np.dot(event['feedback'],row['goal']))<1e-7
                        if variant!='v235_age':
                            detail=row['detail']
                            mode={'v241_outcome':'joint_prior_outcome','v243_mean':'mean_profile'}.get(variant,variant)
                            if n:
                                rebuilt=arithmetic.read([event['source']],hist,errors,keys,mode,c,ad)
                                allocation=rebuilt['allocation'][0]
                                np.testing.assert_array_equal(rebuilt['counts'][:,0],detail['scope_multiplicity'])
                                check('losses',detail['loss_before'],rebuilt['losses'][0])
                                distribution=rebuilt['distribution'][:,0,action]; joint=rebuilt['atoms']
                                profiles=rebuilt['profiles'][0]
                                check('outcome_mean',row['outcome_mean'],rebuilt['pooled'][0,action]@np.array([e['feedback'] for e in hist]))
                                check('unknown_mass',row['unknown_mass'],(allocation*rebuilt['distribution'][:,0,:,0].T).sum(-1))
                                np.testing.assert_allclose(rebuilt['distribution'].sum(-1),1,atol=1e-12)
                            else:
                                distribution=np.ones((21,1)); joint=np.zeros((1,8)); profiles=np.zeros((3,168))
                                allocation=np.full((3,21),1/21)
                            check('allocation',detail['allocation'],allocation)
                            check('temporal_allocation',detail['temporal_allocation'],allocation.reshape(3,7,3).sum(-2))
                            actual_joint=np.array(event['feedback']+event['next']+[float(event['terminal'])])*np.array([1/np.sqrt(2)]*2+[1/np.sqrt(5)]*5+[1.])
                            joint_score=arithmetic.energy(distribution,joint,actual_joint)
                            outcome_score=arithmetic.energy(distribution,joint[:,[0,1,7]],actual_joint[[0,1,7]])
                            assert detail['score']['forecast_memory_size']==n
                            check('joint_score',detail['score']['error'],joint_score[0]); joint_checked+=1
                            check('joint_mean',detail['joint_mean'],distribution@joint)
                            check('profile',detail['profile_before'],profiles[action])
                            errors['joint'].append(np.array(detail['score']['error']))
                            if 'outcome_score' in detail:
                                stored=detail['outcome_score']; assert stored['forecast_memory_size']==n
                                check('outcome_score',stored['error'],outcome_score[0]); outcome_checked+=1
                                np.testing.assert_allclose(np.array(stored['distance_to_actual'])-.5*np.array(stored['pair_distance']),stored['error'],atol=4e-6)
                                errors['outcome'].append(np.array(stored['error']))
                            else: errors['outcome'].append(outcome_score[0])
                            mean=(np.asarray(detail['joint_mean'])[:,:2]*np.sqrt(2)-np.array(event['feedback']))**2
                            mean=mean.mean(-1)
                            if variant!='v241_outcome':
                                assert detail['mean_score']['forecast_memory_size']==n
                                check('mean_score',detail['mean_score']['error'],mean)
                                errors['mean'].append(np.array(detail['mean_score']['error']))
                            else: errors['mean'].append(mean)
                            assert detail['score_used']=='outcome_for_scope'
                            assert detail['time_score_used']=={'v241_outcome':'outcome','v243_mean':'mean','episode_step':'completed_step','episode_path':'completed_path'}[variant]
                            if variant in ('episode_step','episode_path'):
                                assert detail['trajectory_before']==dict(episodes=ep,rows=completed_end)
                                if event['terminal']:
                                    credit=detail['episode_credit']; end=n+1; start=completed_end
                                    assert credit['start']==start and credit['end']==end
                                    assert credit['event_ids']==[e['id'] for e in hist[start:]]+[event['id']]
                                    length=end-start; gamma=c['discount']
                                    coeff=np.zeros((length,length)); horizons=[]
                                    for i in range(length):
                                        values=gamma**np.arange(length-i)
                                        horizons.append(float(values.sum()))
                                        coeff[i,i:]=values/values.sum()
                                    actual_errors=np.array(errors['mean'][start:end])
                                    check('path_credit',credit['path_errors'],coeff@actual_errors)
                                    check('credit_step',credit['step_errors'],actual_errors)
                                    check('credit_mass',credit['prefix_mass'],np.full(length,1/length))
                                    check('horizons',credit['horizons'],np.array(horizons))
                                    assert abs(sum(credit['prefix_mass'])-1)<1e-6
                                    assert detail['trajectory_after']==dict(episodes=ep+1,rows=end)
                                    completed_end=end; trajectory_checked+=1
                                else:
                                    assert detail['episode_credit'] is None
                                    assert detail['trajectory_after']==dict(episodes=ep,rows=completed_end)
                            keys.append(np.array(detail['profile_before']))
                        hist.append(event); records+=1
                        if event['terminal']:
                            terminals.append((ep,row['score'])); ep+=1; step=0
                        else: step+=1
                assert len(hist)==run['actual_actions']; assert [i for i,_ in terminals]==list(range(128))
                values=np.array([v for _,v in terminals])
                for w,(lo,hi) in WINDOWS.items():
                    assert float(values[lo:hi].mean())==run[w]
                    assert run[w]==result['summary'][task][variant]['per_seed'][str(seed)][w]
                episodes+=len(terminals); runs[task,seed,variant]=run
                traces[task,seed,variant]=choices; policies[task,seed,variant]=np.array(policy_rows)
    assert records==contract['actual_action_budget'] and episodes==contract['actual_episode_budget']
    assert max(worst.values())<4e-5,worst
    comparisons={}
    for task in contract['tasks']:
        comparisons[task]={}
        for method in contract['variants'][3:]:
            comparisons[task][method]={}
            for reference in contract['variants']:
                if reference==method: continue
                comparisons[task][method][reference]={}
                for w in WINDOWS:
                    ds=[runs[task,s,method][w]-runs[task,s,reference][w] for s in contract['seeds']]
                    comparisons[task][method][reference][w]=dict(mean=float(np.mean(ds)),per_seed=ds,
                        positive=sum(d>0 for d in ds),zero=sum(d==0 for d in ds),negative=sum(d<0 for d in ds))
    equivalent={}
    for variant in ('episode_step','episode_path'):
        matched=0; max_difference=0.
        for task in contract['tasks']:
            if task=='delayed': continue
            for seed in contract['seeds']:
                matched+=int(traces[task,seed,variant]==traces[task,seed,'v243_mean'])
                max_difference=max(max_difference,float(np.max(np.abs(policies[task,seed,variant]-policies[task,seed,'v243_mean']))))
        equivalent[variant]=dict(matched_runs=matched,total_runs=24,max_policy_difference=max_difference)
        assert matched==24 and max_difference<4e-6
    review=dict(status='stored_trajectory_credit_forecasts_scores_completion_and_results_match',actual_records_read=records,
        actual_episodes_reconstructed=episodes,joint_scores_checked=joint_checked,outcome_scores_checked=outcome_checked,completed_episode_credits_checked=trajectory_checked,single_step_equivalence=equivalent,
        max_numerical_differences=worst,comparisons=comparisons,inputs_unchanged=True,new_environment_calls=0,parameter_updates=0,
        limit='Independent NumPy formulas use stored earlier errors/profiles. No new learner/world execution, no independent scientific replication. Full successor-Q checked by directed unit arithmetic, not all trajectories. Old age-only forecasts are not rederived here; its choices/counts/results/hash are checked.')
    with (output/'stored_review.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(review,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({k:v for k,v in review.items() if k!='comparisons'},indent=2))


if __name__=='__main__': main()
