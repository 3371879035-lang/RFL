"""Stored-only independent equations for the new actual-outcome value path."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np
import arithmetic as ar

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}

def main():
    c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'));out=HERE/'run1'
    result=json.loads((out/'result.json').read_text(encoding='utf-8'));models=json.loads((out/'models.json').read_text(encoding='utf-8'))
    pins=json.loads((out/'inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    old=HERE.parent/'practice_policy_v247/run1/delayed_1103'
    v235=json.loads((old/'v235_soft.json').read_text(encoding='utf-8'))['weights_before']
    v246=json.loads((old/'v246_soft.json').read_text(encoding='utf-8'))['weights_before']
    oldrouter=json.loads((old/'v246_practice.json').read_text(encoding='utf-8'))['router_weights_before']
    worst={'value':0.,'projection':0.,'router':0.};records=episodes=projections=value_queries=router_trials=0;runs={}
    for ti,task in enumerate(c['tasks']):
        for seed in c['seeds']:
            erng=np.random.default_rng(seed);perm=erng.permutation(3);contexts=erng.choice([-1.,1.],128)
            erng.uniform(-1.,1.,128);nuisance=erng.uniform(-.15,.15,(128,2));noise=erng.random(128)
            for variant in c['variants']:
                folder=out/f'{task}_{seed}';run=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                only=variant=='outcome_only';has_value=only or variant.startswith('v248')
                routed=variant in ('v247_practice','v248_practice');nheads=2 if variant=='v247_practice' else 3
                expected={}
                if not only:expected['backbone']=v235 if variant=='v235_soft' else v246
                if has_value:expected['outcome']=models['outcome_hash']
                if routed:expected['router']=oldrouter if nheads==2 else models['router_hash']
                assert run['weights_before']==run['weights_after']==expected and run['parameter_updates']==0
                arng=np.random.default_rng(c['action_rng_base']+seed+1000*ti)
                rrng=np.random.default_rng(c['router_rng_base']+seed+1000*ti)
                vrng=np.random.default_rng(c['outcome_rng_base']+seed+1000*ti)
                ep=step=n=nvalue=0;history=[];pending=[];trials=[];scores=[];head_history=[]
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        row=json.loads(line);e=row['event'];a=e['action'];q=np.array(row['q'])
                        assert (row['episode'],row['step'],row['memory_events_after'])==(ep,step,n+1)
                        assert e['id']==f'{task}/{seed}/{variant}/{ep}/{step}' and row['goal']==[1.,0.]
                        if not only:
                            base=np.array(row['original_policy']);ex=np.exp((q-q.max())/.15)
                            np.testing.assert_allclose(base,.85*ex/ex.sum()+.05,atol=3e-7)
                            assert row['q_kind']=='backbone_planning'
                        else:assert row['original_policy'] is None and row['q_kind']=='actual_trajectory_mean'
                        if step==0:
                            x=np.array([contexts[ep],0.,0.,*nuisance[ep]],np.float32)
                            if task=='nuisance_shift' and ep>=64:x[3]+=2.;x[4]-=2.
                            if routed:
                                entry=row['trial_start'];z=np.r_[np.sort(base),row['goal']]
                                assert entry['memory_trials']==ep;np.testing.assert_array_equal(entry['profile'],z)
                                aa,bb=ar.router_posterior(z,trials,nheads)
                                error=max(np.max(np.abs(aa-entry['alpha'])),np.max(np.abs(bb-entry['beta'])))
                                worst['router']=max(worst['router'],float(error))
                                np.testing.assert_allclose(entry['alpha'],aa,atol=2e-5,rtol=1e-6)
                                np.testing.assert_allclose(entry['beta'],bb,atol=2e-5,rtol=1e-6)
                                sample=rrng.beta(np.array(entry['alpha']),np.array(entry['beta']))
                                np.testing.assert_array_equal(entry['samples'],sample);head=int(np.argmax(sample));assert entry['head']==head
                            elif variant=='v248_uniform':
                                head=int(rrng.integers(3));assert row['uniform_selection']==head and row['trial_start'] is None
                            else:head=2 if only else 0;assert row['trial_start'] is None
                        else:assert row['trial_start'] is None and row['uniform_selection'] is None
                        assert row['head']==head;np.testing.assert_array_equal(e['source'],x)
                        if head==2:
                            vp=row['value_record'];assert vp['episodes']==ep and vp['rows']==sum(len(h['actions']) for h in history) and vp['query_index']==nvalue
                            aa,bb,mm=ar.value_posterior(x,row['goal'],history)
                            error=max(np.max(np.abs(aa-vp['alpha'])),np.max(np.abs(bb-vp['beta'])),np.max(np.abs(mm-vp['evidence_mass'])))
                            worst['value']=max(worst['value'],float(error))
                            for actual,want in [(vp['alpha'],aa),(vp['beta'],bb),(vp['evidence_mass'],mm),(vp['mean'],aa/(aa+bb))]:
                                np.testing.assert_allclose(actual,want,atol=2e-5,rtol=1e-6)
                            sample=vrng.beta(np.array(vp['alpha']),np.array(vp['beta']))
                            np.testing.assert_array_equal(sample,vp['samples']);chosen=int(np.argmax(sample));assert chosen==vp['chosen_action']
                            policy=np.eye(3)[chosen];nvalue+=1;value_queries+=1
                            if only:np.testing.assert_allclose(q,aa/(aa+bb),atol=2e-6)
                        else:
                            assert row['value_record'] is None
                            policy=base.copy() if head==0 else (q==q.max()).astype(float)
                            policy/=policy.sum()
                        np.testing.assert_allclose(row['policy'],policy,atol=1e-8)
                        draw=float(arng.random());assert row['draw']==draw
                        assert a==int(np.searchsorted(np.cumsum(row['policy']),draw,side='right'))
                        if task=='delayed' and step==0:
                            first=a;x[1]=1.;x[2]=a-1.;facts=[0.,0.];terminal=False
                        else:
                            ci=int(contexts[ep]>0)
                            if task in ('rule_reversal','stochastic_reversal') and ep>=64:ci=(ci+1)%3
                            ok=a==perm[ci]
                            if task=='delayed':ok=first==perm[ci] and a==perm[(ci+2)%3]
                            if task=='stochastic_reversal':ok=noise[ep]<(.8 if ok else .2)
                            facts=[float(ok),float(not ok)];x[1]=step+1;terminal=True
                        np.testing.assert_array_equal(e['next'],x)
                        assert e['feedback']==facts and e['terminal']==terminal and row['score']==facts[0]
                        pending.append(e);n+=1;records+=1
                        if terminal:
                            if has_value:
                                proj=ar.projection(pending,ep);stored=row['projection']
                                for k in ('episode','event_ids','sources','actions'):assert stored[k]==proj[k]
                                d=float(np.max(np.abs(np.array(stored['returns'])-proj['returns'])))
                                worst['projection']=max(worst['projection'],d)
                                np.testing.assert_allclose(stored['returns'],proj['returns'],atol=1e-7)
                                history.append(proj);projections+=1
                            else:assert row['projection'] is None
                            if routed:
                                end=dict(id=f'{task}/{seed}/{variant}/trial/{ep}',profile=entry['profile'],head=head,outcome=facts[0])
                                assert row['trial_end']==end;trials.append(end);router_trials+=1
                            else:assert row['trial_end'] is None
                            scores.append(facts[0]);head_history.append(head);pending=[];ep+=1;episodes+=1;step=0
                        else:
                            assert row['projection'] is None and row['trial_end'] is None;step+=1
                assert ep==128 and n==run['actual_actions'] and nvalue==run['value_queries']
                assert len(history)==run['completed_value_episodes'] and len(trials)==run['actual_router_trials']
                for w,(lo,hi) in WINDOWS.items():
                    assert float(np.mean(scores[lo:hi]))==run[w]==result['summary'][task][variant]['per_seed'][str(seed)][w]
                    assert [float(np.mean(np.array(head_history[lo:hi])==h)) for h in range(3)]==run['head_fraction'][w]
                runs[task,seed,variant]=run
        print('Checked '+task,flush=True)
    assert (episodes,records,projections,router_trials)==(49152,61440,24576,16384)
    assert value_queries==result['value_queries']
    comparisons={}
    for task in c['tasks']:
        comparisons[task]={}
        for pair in c['comparisons']:
            left,right=pair.split('-');ws={}
            for w in WINDOWS:
                ds=[runs[task,s,left][w]-runs[task,s,right][w] for s in c['seeds']]
                ws[w]=dict(percentage_points=100*float(np.mean(ds)),per_seed=dict(zip(map(str,c['seeds']),ds)),positive=sum(d>0 for d in ds),ties=sum(d==0 for d in ds),negative=sum(d<0 for d in ds))
            comparisons[task][pair]=ws
    report=dict(status='new_value_path_real_completed_returns_routing_and_world_outcomes_match',episodes=episodes,records=records,
        completed_value_episodes=projections,actual_router_trials=router_trials,value_queries=value_queries,max_differences=worst,
        comparisons=comparisons,inputs_unchanged=len(pins),new_environment_calls=0,parameter_updates=0,
        limit='All new memory/return/value/routing computations and actual world outcomes reconstructed with NumPy; unchanged old Q internals not rerun. Same-agent check, not independent scientific replication.')
    with (out/'stored_review.json').open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='comparisons'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
