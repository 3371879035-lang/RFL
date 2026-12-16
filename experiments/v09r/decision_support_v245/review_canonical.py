"""Stored NumPy checks, including cold-start complete action-value calculation."""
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
    c,ad=contract['model'],contract['adaptation'];output=HERE/'canonical_run1'
    result=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'))
    new=json.loads((output/'result.json').read_text(encoding='utf-8'))
    for task in contract['tasks']: result['summary'][task].update(new['summary'][task])
    contract['variants']=['v235_age','v241_outcome','v244_path','v245_canonical']
    pins=json.loads((output/'inputs.json').read_text(encoding='utf-8'))
    assert pins=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pins}
    worst={k:0. for k in ('allocation','losses','joint_mean','profile','joint_score','outcome_score','outcome_mean','unknown_mass','mean_score','path_credit','full_q')}
    records=episodes=forecasts=complete_q=credits=0;runs={}
    def check(key,actual,expected):
        diff=float(np.max(np.abs(np.asarray(actual)-expected)));worst[key]=max(worst[key],diff)
    for ti,task in enumerate(contract['tasks']):
        for seed in contract['seeds']:
            for variant in contract['variants']:
                folder=(output if variant=='v245_canonical' else HERE/'run1')/f'{task}_{seed}';run=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert run['weights_before']==run['weights_after'] and run['parameter_updates']==0
                hist=[];errors={k:[] for k in ('joint','outcome','mean')};keys=[];scores=[]
                rng=np.random.default_rng(contract['action_rng_base']+seed+1000*ti)
                ep=step=0;completed_end=0
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as stream:
                    for line in stream:
                        row=json.loads(line);event=row['event'];n=len(hist);a=event['action']
                        assert row['episode']==ep and row['step']==step
                        assert event['id']==f'{task}/{seed}/{variant}/{ep}/{step}'
                        if step: assert event['source']==hist[-1]['next']
                        assert row['memory_events_after']==n+1 and row['parameter_updates']==0
                        assert row['draw']==float(rng.random())
                        policy=np.array(row['policy']);assert abs(policy.sum()-1)<1e-6 and policy.min()>=0
                        assert a==int(np.searchsorted(np.cumsum(policy),row['draw'],side='right'))
                        assert abs(row['score']-np.dot(event['feedback'],row['goal']))<1e-7
                        if variant!='v235_age':
                            detail=row['detail'];s=32 if variant=='v245_canonical' else 7;k=s*3
                            mode={'v241_outcome':'joint_prior_outcome','v244_path':'episode_path','v245_canonical':'combination'}[variant]
                            do_full=variant in ('v244_path','v245_canonical') and ep<32
                            if n:
                                queries=[event['source']]
                                if do_full: queries += [e['next'] for e in hist if not e['terminal']]
                                rebuilt=arithmetic.read(queries,hist,errors,keys,mode,c,ad)
                                allocation=rebuilt['allocation'][0]
                                np.testing.assert_array_equal(rebuilt['counts'][:,0],detail['scope_multiplicity'])
                                check('losses',detail['loss_before'],rebuilt['losses'][0])
                                dist=rebuilt['distribution'][:,0,a];atoms=rebuilt['atoms'];profiles=rebuilt['profiles'][0]
                                check('outcome_mean',row['outcome_mean'],rebuilt['pooled'][0,a]@np.array([e['feedback'] for e in hist]))
                                check('unknown_mass',row['unknown_mass'],(allocation*rebuilt['distribution'][:,0,:,0].T).sum(-1))
                                np.testing.assert_allclose(rebuilt['distribution'].sum(-1),1,atol=1e-12)
                                if do_full:
                                    q=arithmetic.bellman(rebuilt,hist,row['goal'],c)
                                    check('full_q',row['q'],q);complete_q+=1
                                    expected=(1-c['exploration'])*arithmetic.softmax(q/c['temperature'])+c['exploration']/c['actions']
                                    np.testing.assert_allclose(policy,expected,atol=4e-6)
                            else:
                                dist=np.ones((k,1));atoms=np.zeros((1,8));profiles=np.zeros((3,k*8))
                                allocation=np.full((3,k),1/k)
                                np.testing.assert_array_equal(row['q'],np.zeros(3))
                            check('allocation',detail['allocation'],allocation)
                            np.testing.assert_allclose(detail['temporal_allocation'],allocation.reshape(3,s,3).sum(-2),atol=4e-6)
                            target=np.array(event['feedback']+event['next']+[float(event['terminal'])])*np.array([1/np.sqrt(2)]*2+[1/np.sqrt(5)]*5+[1.])
                            joint=arithmetic.energy(dist,atoms,target)[0]
                            outcome=arithmetic.energy(dist,atoms[:,[0,1,7]],target[[0,1,7]])[0]
                            assert detail['score']['forecast_memory_size']==n and detail['outcome_score']['forecast_memory_size']==n
                            check('joint_mean',detail['joint_mean'],dist@atoms)
                            check('profile',detail['profile_before'],profiles[a])
                            check('joint_score',detail['score']['error'],joint);check('outcome_score',detail['outcome_score']['error'],outcome)
                            mean=((np.array(detail['joint_mean'])[:,:2]*np.sqrt(2)-event['feedback'])**2).mean(-1)
                            errors['joint'].append(detail['score']['error']);errors['outcome'].append(detail['outcome_score']['error'])
                            if variant!='v241_outcome':
                                assert detail['mean_score']['forecast_memory_size']==n
                                check('mean_score',detail['mean_score']['error'],mean);errors['mean'].append(detail['mean_score']['error'])
                                assert detail['trajectory_before']==dict(episodes=ep,rows=completed_end)
                                if event['terminal']:
                                    credit=detail['episode_credit'];start=completed_end;end=n+1;length=end-start
                                    assert credit['start']==start and credit['end']==end
                                    assert credit['event_ids']==[e['id'] for e in hist[start:]]+[event['id']]
                                    matrix=np.zeros((length,length))
                                    for i in range(length):
                                        coeff=c['discount']**np.arange(length-i);matrix[i,i:]=coeff/coeff.sum()
                                    actual=np.array(errors['mean'][start:end]);check('path_credit',credit['path_errors'],matrix@actual)
                                    np.testing.assert_allclose(credit['step_errors'],actual,atol=1e-7)
                                    np.testing.assert_allclose(credit['prefix_mass'],np.full(length,1/length),atol=1e-7)
                                    assert detail['trajectory_after']==dict(episodes=ep+1,rows=end)
                                    completed_end=end;credits+=1
                                else:
                                    assert detail['episode_credit'] is None
                                    assert detail['trajectory_after']==dict(episodes=ep,rows=completed_end)
                            else:errors['mean'].append(mean.tolist())
                            keys.append(detail['profile_before']);forecasts+=1
                        hist.append(event);records+=1
                        if event['terminal']:
                            scores.append(row['score']);ep+=1;step=0
                        else:step+=1
                assert ep==128 and len(hist)==run['actual_actions']
                for w,(lo,hi) in WINDOWS.items():
                    assert float(np.mean(scores[lo:hi]))==run[w]==result['summary'][task][variant]['per_seed'][str(seed)][w]
                episodes+=ep;runs[task,seed,variant]=run
        print(f'Checked {task}',flush=True)
    assert records==contract['actual_action_budget'] and episodes==contract['actual_episode_budget']
    assert max(worst.values())<4e-5,worst
    comparison={}
    for task in contract['tasks']:
        comparison[task]={}
        for other in contract['variants'][:-1]:
            comparison[task][other]={}
            for w in WINDOWS:
                differences=[runs[task,s,'v245_canonical'][w]-runs[task,s,other][w] for s in contract['seeds']]
                comparison[task][other][w]=dict(mean=float(np.mean(differences)),per_seed=differences,
                    positive=sum(v>0 for v in differences),zero=sum(v==0 for v in differences),negative=sum(v<0 for v in differences))
    out=dict(status='stored_forecasts_credit_choices_and_results_match',records=records,episodes=episodes,
        forecasts=forecasts,completed_credits=credits,full_q_checks=complete_q,max_differences=worst,
        comparisons=comparison,inputs_unchanged=True,new_environment_calls=0,parameter_updates=0,
        limit='NumPy stored-record check, not independent scientific replication. Full successor-Q independently reconstructed for V244 and V245 first32 only. Old V235 predictions not independently rederived; its choices/counts/results/hash checked.')
    with (output/'stored_review.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!='comparisons'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
