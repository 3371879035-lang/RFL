"""Reconstruct actual stored error sharing, scoring and task results in numpy."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    contract=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    c=contract['model']; ad=contract['adaptation']; alpha=c['prior_mass']
    masks=np.concatenate((np.ones((1,5)),np.zeros((1,5)),np.eye(5)))
    scales=np.array([1/np.sqrt(2)]*2+[1/np.sqrt(5)]*5+[1.])
    tau=np.tile(ad['time_constants'],7)
    summary=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'))
    pins=json.loads((HERE/'run1/inputs.json').read_text(encoding='utf-8'))
    assert pins=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pins}
    worst={key:0. for key in ('energy','reliability','allocation','joint_mean','immediate_mean','weight_sum')}
    records=episodes=checked=0; raw_runs={}; support={}
    for task in contract['tasks']:
        for seed in contract['seeds']:
            for variant in contract['variants']:
                folder=HERE/'run1'/f'{task}_{seed}'
                result=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert result['weights_before']==result['weights_after'] and result['parameter_updates']==0
                hist=[]; errors=[]; atoms=np.zeros((1,8)); pair=np.zeros((1,1)); terminals=[]
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        r=json.loads(line); event=r['event']; n=len(hist); action=event['action']
                        assert event['id']==f'{task}/{seed}/{variant}/{r["episode"]}/{r["step"]}'
                        assert r['memory_events_after']==n+1 and r['parameter_updates']==0
                        p=np.array(r['policy']); assert abs(p.sum()-1)<1e-6
                        assert action==int(np.searchsorted(np.cumsum(p),r['draw'],side='right'))
                        assert abs(r['score']-np.dot(event['feedback'],r['goal']))<1e-7
                        if event['terminal']: terminals.append((r['episode'],r['score']))
                        if variant!='v235_age':
                            detail=r['detail']; score=detail['score']; assert score['forecast_memory_size']==n
                            z=np.array(event['feedback']+event['next']+[float(event['terminal'])])*scales
                            if n:
                                sources=np.array([e['source'] for e in hist]); actions=np.array([e['action'] for e in hist])
                                d=np.einsum('nd,sd->sn',np.abs(sources-np.array(event['source'])),masks)*c['distance_scale']
                                counts=np.stack([((d[:,None]==d[None,:]) | (actions!=a)[None,None,:]).all(-1).sum(0) for a in range(3)],1)
                                np.testing.assert_array_equal(counts,detail['scope_multiplicity'])
                                ages=np.arange(n-1,-1,-1); g=np.exp(-ages/ad['error_time_constant'])[None,:]
                                h=np.eye(3)[actions].T*np.exp(-d[0])[None,:]*g
                                mass=h.sum(1,keepdims=True)
                                if variant=='v236_global':
                                    reliability=np.tile((g@np.array(errors))/(g.sum()+alpha),(3,1))
                                elif variant=='v236_local':
                                    reliability=(h@np.array(errors))/(mass+alpha)
                                else:
                                    if variant=='shared_local':
                                        remainder=g-h; remainder_mass=remainder.sum(1,keepdims=True)
                                        factor=contract['shared_strength']/(contract['shared_strength']+remainder_mass)
                                        b=h+factor*remainder
                                        assert np.min(remainder)>-1e-12 and np.max(b-g)<1e-12
                                        weights=b/b.sum(1,keepdims=True)
                                        if task=='delayed' and r['episode']>=96:
                                            local_share=float(mass[action,0]/b[action].sum())
                                            key=str(r['step']); support.setdefault(key,[]).append(dict(
                                                local_share=local_share,weighted_local_evidence=float(mass[action,0]),
                                                compressed_shared_evidence=float((factor*remainder_mass)[action,0])))
                                    else:
                                        local=h/(mass+(mass==0))
                                        if variant=='local_normalized': weights=local
                                        else:
                                            weights=.5*(local+g/g.sum()); weights/=weights.sum(1,keepdims=True)
                                    if variant!='local_normalized':
                                        worst['weight_sum']=max(worst['weight_sum'],float(np.max(np.abs(weights.sum(1)-1))))
                                    reliability=weights@np.array(errors)
                                logits=-ad['eta']*reliability-np.repeat(np.log(counts).T,3,axis=1)
                                logits-=logits.max(1,keepdims=True); allocation=np.exp(logits); allocation/=allocation.sum(1,keepdims=True)
                                worst['reliability']=max(worst['reliability'],float(np.max(np.abs(reliability-detail['loss_before']))))
                                worst['allocation']=max(worst['allocation'],float(np.max(np.abs(allocation-detail['allocation']))))
                                k=np.exp(-np.repeat(d,3,axis=0)-ages[None]/tau[:,None])*(actions==action)[None]
                                den=k.sum(1,keepdims=True)+alpha
                                distribution=np.concatenate((alpha/den,k/den),1)
                            else:
                                distribution=np.ones((21,1)); allocation=np.ones((3,21))/21
                            prediction=distribution@atoms
                            worst['joint_mean']=max(worst['joint_mean'],float(np.max(np.abs(prediction-detail['joint_mean']))))
                            outcome=(allocation[action]@prediction[:,:2])*np.sqrt(2)
                            worst['immediate_mean']=max(worst['immediate_mean'],float(np.max(np.abs(outcome-r['outcome_mean']))))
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
                for name,(lo,hi) in {'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}.items():
                    assert float(values[lo:hi].mean())==result[name]
                    assert result[name]==summary['summary'][task][variant]['per_seed'][str(seed)][name]
                raw_runs[task,seed,variant]=result; episodes+=len(terminals)
    assert records==contract['actual_action_budget'] and episodes==contract['actual_episode_budget']
    assert max(worst.values())<3e-5,worst
    contrasts={}
    for task in contract['tasks']:
        contrasts[task]={}
        for reference in contract['variants'][:-1]:
            contrasts[task][reference]={}
            for window in ('first32','post_early32','last32','all'):
                values=[raw_runs[task,s,'shared_local'][window]-raw_runs[task,s,reference][window] for s in contract['seeds']]
                contrasts[task][reference][window]=dict(mean=float(np.mean(values)),per_seed=values,
                    positive=sum(v>0 for v in values),zero=sum(v==0 for v in values),negative=sum(v<0 for v in values))
    evidence={stage:{key:dict(mean=float(np.mean([r[key] for r in rows])),median=float(np.median([r[key] for r in rows])),
                            minimum=float(np.min([r[key] for r in rows])),maximum=float(np.max([r[key] for r in rows])))
                    for key in rows[0]} for stage,rows in support.items()}
    result=dict(status='stored_scores_sharing_and_results_match',actual_records_read=records,episodes_rebuilt=episodes,
                joint_program_events_reconstructed=checked,max_numerical_differences=worst,
                delayed_actual_sharing=evidence,contrasts=contrasts,inputs_unchanged=True,
                new_environment_calls=0,parameter_updates=0,
                limit='Independent arithmetic reconstruction of stored energy, sharing, allocations and task windows; not an independent scientific replica or complete independent forward-Q reconstruction.')
    with (HERE/'run1/stored_review.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({key:result[key] for key in ('status','actual_records_read','episodes_rebuilt','joint_program_events_reconstructed',
        'max_numerical_differences','delayed_actual_sharing')},indent=2))


if __name__=='__main__':
    main()
