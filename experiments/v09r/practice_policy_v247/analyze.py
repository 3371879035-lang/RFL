"""Read-only NumPy reconstruction of trial credit, actions and world outcomes."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}

def softmax(x):
    p=np.exp(x-np.max(x));return p/p.sum()

def main():
    c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'));out=HERE/'run1'
    result=json.loads((out/'result.json').read_text(encoding='utf-8'))
    pins=json.loads((out/'inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    oldrun=HERE.parent/'goal_value_credit_v246/run1/delayed_1049'
    hashes={k:json.loads((oldrun/f'{v}.json').read_text(encoding='utf-8'))['weights_before'] for k,v in [('v235','v235_age'),('v246','goal_now')]}
    records=episodes=trial_count=0;worst=0.;runs={};heads={}
    for ti,task in enumerate(c['tasks']):
        for seed in c['seeds']:
            env_rng=np.random.default_rng(seed);perm=env_rng.permutation(3)
            contexts=env_rng.choice([-1.,1.],128);continuous=env_rng.uniform(-1.,1.,128)
            nuisance=env_rng.uniform(-.15,.15,(128,2));noise=env_rng.random(128)
            for variant in c['variants']:
                folder=out/f'{task}_{seed}';run=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                assert run['weights_before']==run['weights_after']==hashes[variant[:4]]
                assert run['router_weights_before']==run['router_weights_after']
                arng=np.random.default_rng(c['action_rng_base']+seed+1000*ti)
                rrng=np.random.default_rng(c['router_rng_base']+seed+1000*ti)
                memory=[];scores=[];chosen=[];ep=step=events=0;practice=variant.endswith('practice')
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        row=json.loads(line);event=row['event'];action=event['action']
                        assert row['episode']==ep and row['step']==step
                        assert event['id']==f'{task}/{seed}/{variant}/{ep}/{step}'
                        assert row['memory_events_after']==events+1 and row['parameter_updates']==0
                        assert row['goal']==[1.,0.]
                        q=np.array(row['q']);base=np.array(row['original_policy'])
                        expected_base=(1-c['model']['exploration'])*softmax(q/c['model']['temperature'])+c['model']['exploration']/3
                        np.testing.assert_allclose(base,expected_base,atol=3e-7)
                        if step==0:
                            x=np.array([contexts[ep],0.,0.,*nuisance[ep]],np.float32)
                            if task=='nuisance_shift' and ep>=64:x[3]+=2.;x[4]-=2.
                            if practice:
                                entry=row['trial_start'];assert entry['memory_trials']==ep
                                z=np.r_[np.sort(base),row['goal']]
                                np.testing.assert_array_equal(z,entry['profile'])
                                alpha=np.ones(2);beta=np.ones(2)
                                if memory:
                                    zs=np.array([m['profile'] for m in memory]);hs=np.array([m['head'] for m in memory]);ys=np.array([m['outcome'] for m in memory])
                                    w=np.exp(-4*np.abs(z-zs).sum(-1)-np.arange(ep-1,-1,-1)/32)
                                    identity=np.eye(2)[hs];alpha+=(w*ys)@identity;beta+=(w*(1-ys))@identity
                                delta=max(np.max(np.abs(alpha-entry['alpha'])),np.max(np.abs(beta-entry['beta'])))
                                worst=max(worst,float(delta))
                                np.testing.assert_allclose(entry['alpha'],alpha,atol=2e-5,rtol=1e-6)
                                np.testing.assert_allclose(entry['beta'],beta,atol=2e-5,rtol=1e-6)
                                samples=rrng.beta(np.array(entry['alpha']),np.array(entry['beta']))
                                np.testing.assert_array_equal(samples,entry['samples'])
                                head=int(np.argmax(samples));assert head==entry['head']
                            else:
                                assert row['trial_start'] is None;head=int(variant.endswith('greedy'))
                        else:assert row['trial_start'] is None
                        assert row['head']==head
                        np.testing.assert_array_equal(event['source'],x)
                        executed=base.copy() if head==0 else (q==q.max()).astype(float)
                        executed/=executed.sum();np.testing.assert_allclose(row['policy'],executed,atol=1e-8)
                        draw=float(arng.random());assert row['draw']==draw
                        assert action==int(np.searchsorted(np.cumsum(row['policy']),draw,side='right'))
                        if task=='delayed' and step==0:
                            first_action=action;x[1]=1.;x[2]=action-1.;facts=[0.,0.];terminal=False
                        else:
                            ci=int(contexts[ep]>0)
                            if task in ('rule_reversal','stochastic_reversal') and ep>=64:ci=(ci+1)%3
                            correct=action==perm[ci]
                            if task=='delayed':correct=first_action==perm[ci] and action==perm[(ci+2)%3]
                            if task=='stochastic_reversal':correct=noise[ep]<(.8 if correct else .2)
                            facts=[float(correct),float(not correct)];x[1]=step+1;terminal=True
                        np.testing.assert_array_equal(event['next'],x)
                        assert event['feedback']==facts and event['terminal']==terminal and row['score']==facts[0]
                        events+=1;records+=1
                        if terminal:
                            if practice:
                                end=row['trial_end'];assert end==dict(id=f'{task}/{seed}/{variant}/trial/{ep}',profile=entry['profile'],head=head,outcome=facts[0])
                                memory.append(end);trial_count+=1
                            else:assert row['trial_end'] is None
                            scores.append(facts[0]);chosen.append(head);ep+=1;episodes+=1;step=0
                        else:
                            assert row['trial_end'] is None;step+=1
                assert ep==128 and events==run['actual_actions'] and len(memory)==run['actual_router_trials']
                assert run['parameter_updates']==0
                for w,(lo,hi) in WINDOWS.items():
                    assert float(np.mean(scores[lo:hi]))==run[w]==result['summary'][task][variant]['per_seed'][str(seed)][w]
                    assert float(np.mean(chosen[lo:hi]))==run['greedy_head_fraction'][w]
                runs[task,seed,variant]=run
        print('Checked '+task,flush=True)
    assert (episodes,records,trial_count)==(40960,51200,16384)
    comparisons={}
    for task in c['tasks']:
        comparisons[task]={}
        for pair in c['comparisons']:
            left,right=pair.split('-');win={}
            for w in WINDOWS:
                ds=[runs[task,seed,left][w]-runs[task,seed,right][w] for seed in c['seeds']]
                win[w]=dict(mean_difference=float(np.mean(ds)),percentage_points=100*float(np.mean(ds)),
                    per_seed=dict(zip(map(str,c['seeds']),ds)),positive=sum(x>0 for x in ds),ties=sum(x==0 for x in ds),negative=sum(x<0 for x in ds))
            comparisons[task][pair]=win
    report=dict(status='actual_policy_trials_and_independent_routing_arithmetic_match',episodes=episodes,records=records,
        actual_router_trials=trial_count,max_posterior_difference=worst,comparisons=comparisons,
        declared_inputs_unchanged=len(pins),new_environment_calls=0,parameter_updates=0,
        limit='Stored actual world transitions rederived with NumPy and all new router/posterior/execution/credit checked. Unchanged backbone Q computation not rederived here; source and parameter hashes bound to V246. Same-agent review, not independent scientific replication.')
    with (out/'stored_review.json').open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='comparisons'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
