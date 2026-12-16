"""Independent numpy reconstruction of stored scores/allocations; no environment."""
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
    c=contract['model']; adaptation=contract['adaptation']; alpha=c['prior_mass']
    masks=np.concatenate((np.ones((1,5)),np.zeros((1,5)),np.eye(5)))
    scales=np.array([1/np.sqrt(2)]*2+[1/np.sqrt(5)]*5+[1.])
    tau=np.tile(adaptation['time_constants'],7)
    worst={k:0. for k in ('energy','local_loss','allocation','joint_mean','immediate_mean')}
    records=episodes=checked=0
    context_stats={}
    run_result=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'))
    pins=json.loads((HERE/'run1/inputs.json').read_text(encoding='utf-8'))
    assert pins=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in pins}
    all_seed_results={}

    for task in contract['tasks']:
        for seed in contract['seeds']:
            for variant in contract['variants']:
                folder=HERE/'run1'/f'{task}_{seed}'
                result=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert result['weights_before']==result['weights_after']
                assert result['parameter_updates']==0
                assert len(result['episodes'])==128
                hist=[]; errors=[]; atoms=np.zeros((1,8)); pair=np.zeros((1,1)); terminals=[]
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        r=json.loads(line); event=r['event']; n=len(hist); a=event['action']
                        assert r['parameter_updates']==0 and r['memory_events_after']==n+1
                        assert event['id']==f'{task}/{seed}/{variant}/{r["episode"]}/{r["step"]}'
                        p=np.array(r['policy'])
                        assert abs(p.sum()-1)<1e-6
                        assert a==int(np.searchsorted(np.cumsum(p),r['draw'],side='right'))
                        assert abs(r['score']-np.dot(event['feedback'],r['goal']))<1e-7
                        if event['terminal']:
                            terminals.append((r['episode'],r['score']))
                        if variant in ('joint_local','immediate_local','joint_global'):
                            detail=r['detail']; score=detail['score']
                            assert score['forecast_memory_size']==n
                            z=np.array(event['feedback']+event['next']+[float(event['terminal'])])*scales
                            if n:
                                source=np.array([v['source'] for v in hist])
                                actions=np.array([v['action'] for v in hist])
                                identity=np.eye(3)[actions]
                                d=np.einsum('nd,sd->sn',np.abs(source-np.array(event['source'])),masks)*c['distance_scale']
                                count=np.stack([((d[:,None,:]==d[None,:,:]) | (actions!=aa)[None,None,:]).all(-1).sum(0) for aa in range(3)],1)
                                np.testing.assert_array_equal(count,np.array(detail['scope_multiplicity']))
                                ages=np.arange(n-1,-1,-1)
                                h=np.exp(-ages/adaptation['error_time_constant'])
                                if variant=='joint_global':
                                    local=np.tile((h@np.array(errors))/(h.sum()+alpha),(3,1))
                                else:
                                    h=np.exp(-d[0])*h
                                    per_action=identity.T*h[None]
                                    local=(per_action@np.array(errors))/(per_action.sum(1,keepdims=True)+alpha)
                                score_logits=-adaptation['eta']*local-np.repeat(np.log(count).T,3,axis=1)
                                score_logits-=score_logits.max(1,keepdims=True)
                                allocation=np.exp(score_logits); allocation/=allocation.sum(1,keepdims=True)
                                worst['local_loss']=max(worst['local_loss'],float(np.max(np.abs(local-np.array(detail['loss_before'])))))
                                worst['allocation']=max(worst['allocation'],float(np.max(np.abs(allocation-np.array(detail['allocation'])))))
                                k=np.exp(-np.repeat(d,3,axis=0)-ages[None]/tau[:,None])*(actions==a)[None]
                                den=k.sum(1,keepdims=True)+alpha
                                distribution=np.concatenate((alpha/den,k/den),1)
                                if variant=='joint_local' and task=='delayed' and r['episode']>=96:
                                    h=np.exp(-d[0]-ages/adaptation['error_time_constant'])*(actions==a)
                                    entry=context_stats.setdefault(str(r['step']),[])
                                    entry.append(dict(weighted_observations=float(h.sum()),
                                                      effective_count=float(h.sum()**2/(h@h)) if h@h else 0.,
                                                      full_scope_mass=float(np.array(detail['allocation'])[a,:3].sum())))
                            else:
                                distribution=np.ones((21,1)); allocation=np.ones((3,21))/21
                            joint_mean=distribution@atoms
                            worst['joint_mean']=max(worst['joint_mean'],float(np.max(np.abs(joint_mean-np.array(detail['joint_mean'])))))
                            immediate_mean=(allocation[a]@joint_mean[:,:2])*np.sqrt(2)
                            worst['immediate_mean']=max(worst['immediate_mean'],float(np.max(np.abs(immediate_mean-r['outcome_mean']))))
                            width=2 if variant=='immediate_local' else 8
                            first=distribution@np.linalg.norm(atoms[:,:width]-z[:width],axis=1)
                            second=((distribution@pair)*distribution).sum(1)
                            err=first-.5*second
                            worst['energy']=max(worst['energy'],float(np.max(np.abs(err-np.array(score['error'])))))
                            np.testing.assert_allclose(np.array(score['distance_to_actual'])-.5*np.array(score['pair_distance']),score['error'],atol=3e-6)
                            errors.append(np.array(score['error']))
                            col=np.linalg.norm(atoms[:,:width]-z[:width],axis=1)
                            pair=np.block([[pair,col[:,None]],[col[None,:],np.zeros((1,1))]])
                            atoms=np.concatenate((atoms,z[None]))
                            checked+=1
                        hist.append(event); records+=1
                assert len(hist)==result['actual_actions']
                assert [ep for ep,_ in terminals]==list(range(128))
                scores=np.array([v for _,v in terminals])
                for name,(lo,hi) in {'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}.items():
                    assert float(scores[lo:hi].mean())==result[name]
                    assert result[name]==run_result['summary'][task][variant]['per_seed'][str(seed)][name]
                all_seed_results[task,seed,variant]=result
                episodes+=len(terminals)
    assert records==contract['actual_action_budget'] and episodes==contract['actual_episode_budget']
    assert max(worst.values())<3e-5,worst
    contrasts={}
    for task in contract['tasks']:
        contrasts[task]={}
        for left,right in [('joint_local','v235_adaptive'),('joint_global','v235_adaptive'),
                           ('joint_local','immediate_local'),('joint_local','joint_global'),
                           ('joint_local','v235_age'),('joint_global','v235_age')]:
            contrasts[task][left+' minus '+right]={}
            for window in ('first32','post_early32','last32','all'):
                values=[all_seed_results[task,s,left][window]-all_seed_results[task,s,right][window] for s in contract['seeds']]
                contrasts[task][left+' minus '+right][window]=dict(mean=float(np.mean(values)),per_seed=values,
                    positive=sum(v>0 for v in values),zero=sum(v==0 for v in values),negative=sum(v<0 for v in values))
    counts={stage:{key:dict(mean=float(np.mean([r[key] for r in rows])),median=float(np.median([r[key] for r in rows])),
                           minimum=float(np.min([r[key] for r in rows])),maximum=float(np.max([r[key] for r in rows])))
                   for key in rows[0]} for stage,rows in context_stats.items()}
    summary=dict(status='stored_scores_and_results_match',actual_records_read=records,episodes_rebuilt=episodes,
                 joint_program_events_reconstructed=checked,max_numerical_differences=worst,
                 delayed_local_evidence=counts,contrasts=contrasts,inputs_unchanged=True,
                 new_environment_calls=0,parameter_updates=0,
                 limit='Independent arithmetic reconstruction of stored joint scores, allocations, forecasts and task windows; not an independent replication or all forward-Q reconstruction.')
    with (HERE/'run1/stored_review.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(summary,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({k:summary[k] for k in ('status','actual_records_read','episodes_rebuilt','joint_program_events_reconstructed',
        'max_numerical_differences','delayed_local_evidence')},indent=2))


if __name__=='__main__':
    main()
