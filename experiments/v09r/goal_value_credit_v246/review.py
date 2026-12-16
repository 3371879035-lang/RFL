"""Reconstruct goal credit and actual choices from stored events, without a learner."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import gzip,hashlib,json
from pathlib import Path
import numpy as np
import arithmetic as ar

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}


def main():
    c0=json.loads((HERE/'contract.json').read_text(encoding='utf-8'));c,ad=c0['model'],c0['adaptation'];out=HERE/'run1'
    result=json.loads((out/'result.json').read_text(encoding='utf-8'));pins=json.loads((out/'inputs.json').read_text(encoding='utf-8'))
    assert pins=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pins}
    keys_check=('allocation','losses','profile','outcome_mean','unknown_mass','mean_score','value_forecast','value_target','value_error','full_q','path_credit')
    worst={k:0. for k in keys_check};records=episodes=full_q_count=value_count=credits=0;runs={};traces={};policies={}
    def check(key,actual,expected):
        error=float(np.max(np.abs(np.asarray(actual)-expected)));worst[key]=max(worst[key],error)
    for ti,task in enumerate(c0['tasks']):
        for seed in c0['seeds']:
            for variant in c0['variants']:
                folder=out/f'{task}_{seed}';run=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert run['weights_before']==run['weights_after'] and run['parameter_updates']==0
                hist=[];errors={k:[] for k in ('joint','outcome','mean','value','goals')};keys=[];scores=[];choices=[];pr=[]
                rng=np.random.default_rng(c0['action_rng_base']+seed+1000*ti);ep=step=0;completed=0
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as stream:
                    for line in stream:
                        row=json.loads(line);event=row['event'];n=len(hist);action=event['action'];goal=row['goal']
                        assert row['episode']==ep and row['step']==step and row['memory_events_after']==n+1
                        assert event['id']==f'{task}/{seed}/{variant}/{ep}/{step}'
                        if step:assert event['source']==hist[-1]['next']
                        assert row['draw']==float(rng.random()) and row['parameter_updates']==0
                        policy=np.array(row['policy']);assert abs(policy.sum()-1)<1e-6 and policy.min()>=0
                        assert action==int(np.searchsorted(np.cumsum(policy),row['draw'],side='right'))
                        assert abs(row['score']-np.dot(event['feedback'],goal))<1e-7
                        choices.append((action,row['score']));pr.append(policy)
                        if variant!='v235_age':
                            detail=row['detail'];is_value=variant in ('goal_now','goal_bellman')
                            mode=variant if is_value else 'episode_path';do_full=is_value or ep<32
                            if n:
                                queries=[event['source']]
                                if do_full:queries += [e['next'] for e in hist if not e['terminal']]
                                if variant=='goal_bellman' and not event['terminal']:queries += [event['next']]
                                r=ar.read(queries,hist,errors,keys,mode,c,ad,goal)
                                allocation=r['allocation'][0];profiles=r['profiles'][0]
                                np.testing.assert_array_equal(r['counts'][:,0],detail['scope_multiplicity'])
                                check('losses',detail['loss_before'],r['losses'][0]);check('profile',detail['profile_before'],profiles[action])
                                check('outcome_mean',row['outcome_mean'],r['pooled'][0,action]@np.array([e['feedback'] for e in hist]))
                                check('unknown_mass',row['unknown_mass'],(allocation*r['distribution'][:,0,:,0].T).sum(-1))
                                np.testing.assert_allclose(r['distribution'].sum(-1),1,atol=1e-12)
                                if do_full:
                                    q,forecast,critic=ar.plan(r,hist,goal,c,mode)
                                    check('full_q',row['q'],q);full_q_count+=1
                                    np.testing.assert_allclose(policy,(1-c['exploration'])*ar.softmax(q/c['temperature'])+c['exploration']/c['actions'],atol=4e-6)
                                if is_value:
                                    target,immediate,continuation=ar.observed_target(r,critic,event,goal,c,mode)
                                means=(r['distribution'][:,0,action]@r['atoms'])[:,:2]*np.sqrt(2)
                            else:
                                allocation=np.full((3,21),1/21);means=np.zeros((21,2));forecast=np.zeros((21,3))
                                target=immediate=float(np.dot(event['feedback'],goal));continuation=0.
                                np.testing.assert_array_equal(row['q'],np.zeros(3))
                            check('allocation',detail['allocation'],allocation)
                            np.testing.assert_allclose(detail['temporal_allocation'],allocation.reshape(3,7,3).sum(-2),atol=4e-6)
                            mean_error=((means-np.array(event['feedback']))**2).mean(-1)
                            check('mean_score',detail['mean_score']['error'],mean_error)
                            assert detail['mean_score']['forecast_memory_size']==n
                            if is_value:
                                v=detail['value_score'];assert v['forecast_memory_size']==v['target_memory_size']==n
                                assert v['goal']==goal and v['mode']==mode
                                check('value_forecast',v['forecast'],forecast[:,action])
                                check('value_target',[v['target'],v['immediate'],v['continuation']],[target,immediate,continuation])
                                check('value_error',v['error'],(forecast[:,action]-target)**2)
                                errors['value'].append(v['error']);errors['goals'].append(v['goal']);value_count+=1
                                assert detail['score_used']=='goal_value_error'
                            else:assert detail['score_used']=='outcome_for_scope'
                            for key,field in [('joint','score'),('outcome','outcome_score'),('mean','mean_score')]:errors[key].append(detail[field]['error'])
                            keys.append(detail['profile_before'])
                            assert detail['time_score_used']=='completed_path'
                            assert detail['trajectory_before']==dict(episodes=ep,rows=completed)
                            if event['terminal']:
                                credit=detail['episode_credit'];start=completed;end=n+1;length=end-start
                                assert credit['start']==start and credit['end']==end
                                assert credit['event_ids']==[e['id'] for e in hist[start:]]+[event['id']]
                                matrix=np.zeros((length,length))
                                for i in range(length):
                                    cs=c['discount']**np.arange(length-i);matrix[i,i:]=cs/cs.sum()
                                check('path_credit',credit['path_errors'],matrix@np.array(errors['mean'][start:end]))
                                np.testing.assert_allclose(credit['prefix_mass'],np.full(length,1/length),atol=1e-7)
                                assert detail['trajectory_after']==dict(episodes=ep+1,rows=end)
                                completed=end;credits+=1
                            else:
                                assert detail['episode_credit'] is None and detail['trajectory_after']==dict(episodes=ep,rows=completed)
                        hist.append(event);records+=1
                        if event['terminal']:scores.append(row['score']);ep+=1;step=0
                        else:step+=1
                assert ep==128 and len(hist)==run['actual_actions']
                for w,(lo,hi) in WINDOWS.items():assert float(np.mean(scores[lo:hi]))==run[w]==result['summary'][task][variant]['per_seed'][str(seed)][w]
                episodes+=ep;runs[task,seed,variant]=run;traces[task,seed,variant]=choices;policies[task,seed,variant]=np.array(pr)
        print('Checked '+task,flush=True)
    assert records==c0['actual_action_budget'] and episodes==c0['actual_episode_budget']
    assert max(worst.values())<4e-5,worst
    eq=0;max_policy=0.
    for task in c0['tasks']:
        if task=='delayed':continue
        for seed in c0['seeds']:
            eq+=int(traces[task,seed,'goal_now']==traces[task,seed,'goal_bellman'])
            max_policy=max(max_policy,float(np.max(np.abs(policies[task,seed,'goal_now']-policies[task,seed,'goal_bellman']))))
    assert eq==24 and max_policy==0
    comparisons={}
    for task in c0['tasks']:
        comparisons[task]={}
        for method in ('goal_now','goal_bellman'):
            comparisons[task][method]={}
            for other in c0['variants']:
                if method==other:continue
                comparisons[task][method][other]={}
                for w in WINDOWS:
                    ds=[runs[task,s,method][w]-runs[task,s,other][w] for s in c0['seeds']]
                    comparisons[task][method][other][w]=dict(mean=float(np.mean(ds)),per_seed=ds,positive=sum(d>0 for d in ds),zero=sum(d==0 for d in ds),negative=sum(d<0 for d in ds))
    report=dict(status='stored_goal_forecasts_frozen_targets_credit_and_actual_actions_match',records=records,episodes=episodes,value_scores_checked=value_count,
        full_q_checks=full_q_count,completed_credits=credits,max_differences=worst,single_step_equivalence=dict(matched_runs=eq,total_runs=24,max_policy_difference=max_policy),
        comparisons=comparisons,inputs_unchanged=True,new_environment_calls=0,parameter_updates=0,
        limit='Independent NumPy equations but same-agent review, not independent scientific replication. All new-method Q/targets rebuilt; V244 Q first32 only. Original full joint-energy scores and V235 forecasts not independently rederived here; actual choices, counts, results and hashes checked.')
    with (out/'stored_review.json').open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='comparisons'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
