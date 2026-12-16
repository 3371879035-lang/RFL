"""Stored-record numerical reconstruction; no Torch, model execution or environment."""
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
    c=contract['model']; ad=contract['adaptation']; ref=contract['reference_index']
    output=HERE/'run1'; summary=json.loads((output/'result.json').read_text(encoding='utf-8'))
    pins=json.loads((output/'inputs.json').read_text(encoding='utf-8'))
    assert pins=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pins}
    worst={k:0. for k in ('allocation','losses','joint_mean','task_mean','profile','actual_projection','joint_score','task_score','outcome_score')}
    records=episodes=joint_checked=task_checked=0; runs={}; traces={}
    def check(key,actual,expected):
        error=float(np.max(np.abs(np.asarray(actual)-expected))); worst[key]=max(worst[key],error)
    for task_index,task in enumerate(contract['tasks']):
        for seed in contract['seeds']:
            for variant in contract['variants']:
                folder=output/f'{task}_{seed}'
                run=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert run['weights_before']==run['weights_after'] and run['parameter_updates']==0
                hist=[]; errors={k:[] for k in ('joint','task','outcome')}; keys=[]; terminals=[]; choices=[]
                rng=np.random.default_rng(930000+seed+1000*task_index)
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as stream:
                    for line in stream:
                        row=json.loads(line); event=row['event']; n=len(hist); action=event['action']
                        assert event['id']==f'{task}/{seed}/{variant}/{row["episode"]}/{row["step"]}'
                        assert row['memory_events_after']==n+1 and row['parameter_updates']==0
                        assert row['draw']==float(rng.random())
                        policy=np.array(row['policy']); assert abs(policy.sum()-1)<1e-6
                        assert action==int(np.searchsorted(np.cumsum(policy),row['draw'],side='right'))
                        assert abs(row['score']-np.dot(event['feedback'],row['goal']))<1e-7
                        choices.append(action)
                        if event['terminal']: terminals.append((row['episode'],row['score']))
                        if variant!='v235_age':
                            detail=row['detail']; mode='profile_transfer' if variant=='v238_joint' else variant
                            if n:
                                rebuilt=arithmetic.read([event['source']],hist,errors,keys,mode,c,ad,ref)
                                allocation=rebuilt['allocation'][0]
                                np.testing.assert_array_equal(rebuilt['counts'][:,0],detail['scope_multiplicity'])
                                check('allocation',detail['allocation'],allocation)
                                check('losses',detail['loss_before'],rebuilt['losses'][0])
                                actions=np.array([e['action'] for e in hist])
                                k=rebuilt['kernels'][:,0]*(actions==action)[None]
                                den=rebuilt['denominator'][:,0,action:action+1]
                                distribution=np.concatenate((c['prior_mass']/den,k/den),1)
                                joint=rebuilt['joint_atoms']; task_atoms=rebuilt['task_atoms']
                                profiles=rebuilt['profiles'][0]
                            else:
                                distribution=np.ones((21,1)); joint=np.zeros((1,8)); task_atoms=np.zeros((1,9))
                                allocation=np.full((3,21),1/21)
                                width=9 if variant in ('task_profile','task_both') else 8
                                profiles=np.zeros((3,21*width))
                            actual_joint=np.array(event['feedback']+event['next']+[float(event['terminal'])])*np.array([1/np.sqrt(2)]*2+[1/np.sqrt(5)]*5+[1.])
                            joint_score=arithmetic.energy(distribution,joint,actual_joint)
                            assert detail['score']['forecast_memory_size']==n
                            check('joint_score',detail['score']['error'],joint_score[0]); joint_checked+=1
                            check('joint_mean',detail['joint_mean'],distribution@joint)
                            check('profile',detail['profile_before'],profiles[action])
                            errors['joint'].append(np.array(detail['score']['error']))
                            if variant!='v238_joint':
                                actual=arithmetic.project(np.array([event['feedback']]),np.array([event['next']]),
                                    np.array([event['terminal']],float),np.array([e['source'] for e in hist]),
                                    np.array([e['action'] for e in hist],int),np.array([e['feedback'] for e in hist]),c)[0]
                                scores=detail['scores']; check('actual_projection',scores['actual_task_projection'],actual)
                                task_score=arithmetic.energy(distribution,task_atoms,actual)
                                outcome_score=arithmetic.energy(distribution,task_atoms[:,[0,1,8]],actual[[0,1,8]])
                                check('task_mean',detail['task_mean'],distribution@task_atoms)
                                for name,value in (('task',task_score),('outcome',outcome_score)):
                                    assert scores[name]['forecast_memory_size']==n
                                    check(name+'_score',scores[name]['error'],value[0])
                                    np.testing.assert_allclose(np.array(scores[name]['distance_to_actual'])-.5*np.array(scores[name]['pair_distance']),scores[name]['error'],atol=4e-6)
                                    errors[name].append(np.array(scores[name]['error']))
                                used='outcome' if variant=='outcome_score' else ('task' if variant in ('task_score','task_both') else 'joint')
                                assert detail['score_used']==used; task_checked+=1
                            keys.append(np.array(detail['profile_before']))
                        hist.append(event); records+=1
                assert len(hist)==run['actual_actions']; assert [i for i,_ in terminals]==list(range(128))
                values=np.array([v for _,v in terminals])
                for w,(lo,hi) in WINDOWS.items():
                    assert float(values[lo:hi].mean())==run[w]
                    assert run[w]==summary['summary'][task][variant]['per_seed'][str(seed)][w]
                episodes+=len(terminals); runs[task,seed,variant]=run; traces[task,seed,variant]=choices
    assert records==contract['actual_action_budget'] and episodes==contract['actual_episode_budget']
    assert max(worst.values())<4e-5,worst
    comparisons={}
    for task in contract['tasks']:
        comparisons[task]={}
        for method in contract['variants'][2:]:
            comparisons[task][method]={}
            for reference in contract['variants']:
                if reference==method: continue
                comparisons[task][method][reference]={}
                for w in WINDOWS:
                    ds=[runs[task,s,method][w]-runs[task,s,reference][w] for s in contract['seeds']]
                    comparisons[task][method][reference][w]=dict(mean=float(np.mean(ds)),per_seed=ds,
                        positive=sum(d>0 for d in ds),zero=sum(d==0 for d in ds),negative=sum(d<0 for d in ds))
    same=sum(traces[t,s,'task_score']==traces[t,s,'outcome_score'] for t in contract['tasks'] if t!='delayed' for s in contract['seeds'])
    result=dict(status='stored_projection_chronology_scores_profiles_and_results_match',actual_records_read=records,
                actual_episodes_reconstructed=episodes,joint_scores_checked=joint_checked,task_and_outcome_scores_checked=task_checked,
                max_numerical_differences=worst,non_delayed_task_vs_outcome_same_action_runs=same,
                non_delayed_task_vs_outcome_total_runs=72,comparisons=comparisons,inputs_unchanged=True,
                new_environment_calls=0,parameter_updates=0,
                limit='Separate NumPy arithmetic on stored data, not an independent scientific experiment. Full successor-Q is checked in directed tests, not every captured trajectory. No inferred future value is labeled an observed return.')
    with (output/'stored_review.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='comparisons'},indent=2))


if __name__=='__main__': main()
