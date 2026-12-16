"""Independent NumPy reconstruction of stored prequential retrieval and results."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}


def main():
    contract=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    c=contract['model']; ad=contract['adaptation']; alpha=c['prior_mass']; ref=contract['reference_index']
    masks=np.concatenate((np.ones((1,5)),np.zeros((1,5)),np.eye(5)))
    scales=np.array([1/np.sqrt(2)]*2+[1/np.sqrt(5)]*5+[1.])
    tau=np.tile(ad['time_constants'],7)
    summary=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'))
    pins=json.loads((HERE/'run1/inputs.json').read_text(encoding='utf-8'))
    assert pins=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pins}
    worst={key:0. for key in ('energy','reliability','allocation','joint_mean','profile','immediate_mean','weight_sum')}
    records=episodes=checked=profiles_checked=0; raw_runs={}; geometry={}
    for task_index,task in enumerate(contract['tasks']):
        for seed in contract['seeds']:
            for variant in contract['variants']:
                folder=HERE/'run1'/f'{task}_{seed}'
                result=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert result['weights_before']==result['weights_after'] and result['parameter_updates']==0
                hist=[]; errors=[]; profiles=[]; atoms=np.zeros((1,8)); pair=np.zeros((1,1)); terminals=[]
                rng=np.random.default_rng(930000+seed+1000*task_index)
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        r=json.loads(line); event=r['event']; n=len(hist); action=event['action']
                        assert event['id']==f'{task}/{seed}/{variant}/{r["episode"]}/{r["step"]}'
                        assert r['memory_events_after']==n+1 and r['parameter_updates']==0
                        assert r['draw']==float(rng.random())
                        p=np.array(r['policy']); assert abs(p.sum()-1)<1e-6
                        assert action==int(np.searchsorted(np.cumsum(p),r['draw'],side='right'))
                        assert abs(r['score']-np.dot(event['feedback'],r['goal']))<1e-7
                        if event['terminal']: terminals.append((r['episode'],r['score']))
                        if variant!='v235_age':
                            detail=r['detail']; score=detail['score']; assert score['forecast_memory_size']==n
                            z=np.array(event['feedback']+event['next']+[float(event['terminal'])])*scales
                            if n:
                                sources=np.array([e['source'] for e in hist]); actions=np.array([e['action'] for e in hist])
                                identity=np.eye(3)[actions]
                                d=np.einsum('nd,sd->sn',np.abs(sources-np.array(event['source'])),masks)*c['distance_scale']
                                counts=np.stack([((d[:,None]==d[None,:]) | (actions!=a)[None,None,:]).all(-1).sum(0) for a in range(3)],1)
                                np.testing.assert_array_equal(counts,detail['scope_multiplicity'])
                                ages=np.arange(n-1,-1,-1)
                                kernels=np.exp(-np.repeat(d,3,axis=0)-ages[None]/tau[:,None])
                                denominator=kernels@identity+alpha
                                means=np.einsum('kn,na,nd->akd',kernels,identity,atoms[1:])/denominator.T[...,None]
                                current_profiles=(means-means[:,ref:ref+1]).reshape(3,-1)
                                g=np.exp(-ages/ad['error_time_constant'])[None,:]
                                if variant=='v237_shared':
                                    h=identity.T*np.exp(-d[0])[None,:]*g
                                else:
                                    keys=np.array(profiles)
                                    if variant=='profile_unlinked': keys=np.roll(keys,1,0)
                                    pd=np.abs(current_profiles[:,None]-keys[None]).sum(-1)*c['distance_scale']/21
                                    h=g*np.exp(-pd)*identity.T
                                remainder=g-h
                                b=h+contract['shared_strength']/(contract['shared_strength']+remainder.sum(1,keepdims=True))*remainder
                                weights=b/b.sum(1,keepdims=True)
                                if variant=='global_credit': weights=np.broadcast_to(g/g.sum(),weights.shape)
                                worst['weight_sum']=max(worst['weight_sum'],float(np.max(np.abs(weights.sum(1)-1))))
                                error_array=np.array(errors)
                                if variant=='v237_shared': reliability=weights@error_array
                                else: reliability=weights@(error_array-error_array[:,ref:ref+1])
                                if variant=='credit_off': reliability=np.zeros_like(reliability)
                                logits=-ad['eta']*reliability-np.repeat(np.log(counts).T,3,axis=1)
                                logits-=logits.max(1,keepdims=True); allocation=np.exp(logits); allocation/=allocation.sum(1,keepdims=True)
                                worst['reliability']=max(worst['reliability'],float(np.max(np.abs(reliability-detail['loss_before']))))
                                worst['allocation']=max(worst['allocation'],float(np.max(np.abs(allocation-detail['allocation']))))
                                k=kernels*(actions==action)[None]; den=denominator[:,action:action+1]
                                distribution=np.concatenate((alpha/den,k/den),1)
                                if variant in ('v237_shared','profile_transfer'):
                                    key=f'{task}/{variant}'
                                    geometry.setdefault(key,[]).append(dict(episode=r['episode'],
                                        local_mass=float(h[action].sum()),
                                        concentration_inverse=float(1/np.sum(weights[action]**2))))
                            else:
                                distribution=np.ones((21,1)); allocation=np.ones((3,21))/21
                                current_profiles=np.zeros((3,168))
                            prediction=distribution@atoms
                            worst['joint_mean']=max(worst['joint_mean'],float(np.max(np.abs(prediction-detail['joint_mean']))))
                            outcome=(allocation[action]@prediction[:,:2])*np.sqrt(2)
                            worst['immediate_mean']=max(worst['immediate_mean'],float(np.max(np.abs(outcome-r['outcome_mean']))))
                            if variant!='v237_shared':
                                worst['profile']=max(worst['profile'],float(np.max(np.abs(current_profiles[action]-detail['profile_before']))))
                                # Stored key is the forecast BEFORE this event; never recalculate using its new outcome.
                                profiles.append(np.array(detail['profile_before'])); profiles_checked+=1
                            first=distribution@np.linalg.norm(atoms-z,axis=1)
                            second=((distribution@pair)*distribution).sum(1)
                            err=first-.5*second
                            worst['energy']=max(worst['energy'],float(np.max(np.abs(err-score['error']))))
                            np.testing.assert_allclose(np.array(score['distance_to_actual'])-.5*np.array(score['pair_distance']),score['error'],atol=3e-6)
                            errors.append(np.array(score['error']))
                            col=np.linalg.norm(atoms-z,axis=1)
                            pair=np.block([[pair,col[:,None]],[col[None,:],np.zeros((1,1))]])
                            atoms=np.concatenate((atoms,z[None])); checked+=1
                        hist.append(event); records+=1
                assert len(hist)==result['actual_actions']
                assert [ep for ep,_ in terminals]==list(range(128))
                values=np.array([v for _,v in terminals])
                for name,(lo,hi) in WINDOWS.items():
                    assert float(values[lo:hi].mean())==result[name]
                    assert result[name]==summary['summary'][task][variant]['per_seed'][str(seed)][name]
                raw_runs[task,seed,variant]=result; episodes+=len(terminals)
    assert records==contract['actual_action_budget'] and episodes==contract['actual_episode_budget']
    assert max(worst.values())<4e-5,worst
    contrasts={}
    for task in contract['tasks']:
        contrasts[task]={}
        for reference in contract['variants']:
            if reference=='profile_transfer': continue
            contrasts[task][reference]={}
            for window in WINDOWS:
                values=[raw_runs[task,s,'profile_transfer'][window]-raw_runs[task,s,reference][window] for s in contract['seeds']]
                contrasts[task][reference][window]=dict(mean=float(np.mean(values)),per_seed=values,
                    positive=sum(v>0 for v in values),zero=sum(v==0 for v in values),negative=sum(v<0 for v in values))
    support={key:{window:{metric:float(np.mean([r[metric] for r in rows if lo<=r['episode']<hi]))
                         for metric in ('local_mass','concentration_inverse')}
                  for window,(lo,hi) in WINDOWS.items()} for key,rows in geometry.items()}
    result=dict(status='stored_pre_event_profiles_actual_scores_allocations_and_results_match',
                actual_records_read=records,episodes_rebuilt=episodes,joint_events_reconstructed=checked,
                pre_event_profiles_reconstructed=profiles_checked,max_numerical_differences=worst,
                contrasts=contrasts,retrieval_geometry=support,inputs_unchanged=True,
                new_environment_calls=0,parameter_updates=0,
                limit='Independent stored arithmetic, not an independent scientific replica. Full successor-Q reconstruction is in directed tests, not every stored trajectory. Retrieval concentration is not independent sample size or calibrated confidence.')
    with (HERE/'run1/stored_review.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({key:result[key] for key in ('status','actual_records_read','episodes_rebuilt',
        'joint_events_reconstructed','pre_event_profiles_reconstructed','max_numerical_differences')},indent=2))


if __name__=='__main__':
    main()
